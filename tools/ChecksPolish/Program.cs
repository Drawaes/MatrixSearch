using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    [LibraryImport("matrix_discovery",EntryPoint="polish_regularized")]
    private static partial int Regular(double* x,double* s,int r,int count,int steps,int history,out float ms,double lambda);

    [LibraryImport("matrix_discovery",EntryPoint="polish")]
    private static partial int Legacy(double* x,double* s,int r,int count,int steps,int history,out float ms);

    [LibraryImport("matrix_discovery",EntryPoint="polish_projected")]
    private static partial int LegacyProjected(double* x,double* s,int r,int count,int steps,int history,out float ms,
        int dim,int* offset,int* index,double* weight);

    private static double TermNorm(ReadOnlySpan<double> x,int i) =>
        Math.Sqrt(Square(x.Slice(i,16))*Square(x.Slice(i+16,16))*Square(x.Slice(i+32,16)));

    private static double Square(ReadOnlySpan<double> x){
        double s=0;
        foreach(double v in x)s+=v*v;
        return s;
    }

    // Compute the penalty by summing individual squared tensor entries. This
    // checks the GPU's factored norm calculation even when one leg is zero.
    private static double Loss(ReadOnlySpan<double> x) => Reference(x,0,null).Sse;

    private static (double Sse,double Objective) Reference(ReadOnlySpan<double> x,double lambda,double[]? gradient){
        double sse=0,penalty=0;
        for(int i=0;i<16;i++)for(int j=0;j<16;j++)for(int k=0;k<16;k++){
            double error=i/4==k%4 && j/4==i%4 && k/4==j%4?-1:0;
            for(int t=0;t<x.Length;t+=48){
                double product=x[t+i]*x[t+j+16]*x[t+k+32];
                error+=product;
                penalty+=product*product;
            }
            sse+=error*error;
            if(gradient==null)continue;
            for(int t=0;t<x.Length;t+=48){
                int a=t+i,b=t+16+j,c=t+32+k;
                double w=error+lambda*x[a]*x[b]*x[c];
                gradient[a]+=w*x[b]*x[c];
                gradient[b]+=w*x[c]*x[a];
                gradient[c]+=w*x[a]*x[b];
            }
        }
        return (sse,sse+lambda*penalty);
    }

    private static double[] Project(double[] g,LiveTemplate template){
        var y=new double[template.Dim];
        var p=new double[g.Length];
        for(int i=0;i<y.Length;i++){
            for(int j=template.Offsets[i];j<template.Offsets[i+1];j++)
                y[i]+=template.Weights[j]*g[template.Index[j]];
            for(int j=template.Offsets[i];j<template.Offsets[i+1];j++)
                p[template.Index[j]]+=template.Weights[j]*y[i];
        }
        return p;
    }

    private static double maxSseError,maxGradientError;
    private static void Close(double a,double b,string test){
        double error=Math.Abs(a-b)/(1+Math.Abs(a));
        if(test is "initial SSE" or "final SSE")maxSseError=Math.Max(maxSseError,error);
        if(test=="initial gradient")maxGradientError=Math.Max(maxGradientError,error);
        if(!double.IsFinite(a)||!double.IsFinite(b)||Math.Abs(a-b)>2e-9*(1+Math.Abs(a)))
            throw new InvalidDataException($"{test}: {a} vs {b}");
    }

    private static double[] Check(double[] start,int r,int steps,int history,double lambda,
        LiveTemplate? template=null,bool legacy=false){
        int n=r*48,count=start.Length/n;
        var x=(double[])start.Clone();
        var stats=new double[5*count];
        float ms;
        int rc;
        fixed(double* a=x,s=stats,w=template?.Weights)
        fixed(int* offsets=template?.Offsets,index=template?.Index){
            if(template==null)rc=legacy?Legacy(a,s,r,count,steps,history,out ms)
                                     :Regular(a,s,r,count,steps,history,out ms,lambda);
            else rc=legacy?LegacyProjected(a,s,r,count,steps,history,out ms,template.Dim,offsets,index,w)
                          :ProjectedDiscovery(a,s,r,count,steps,history,out ms,template.Dim,offsets,index,w,lambda);
        }
        if(rc!=0||!float.IsFinite(ms)||ms<=0)throw new Exception($"CUDA error {rc}, {ms} ms");
        for(int lane=0;lane<count;lane++){
            int h=5*lane;
            var g=new double[n];
            var input=start.AsSpan(lane*n,n);
            var output=x.AsSpan(lane*n,n);
            var before=Reference(input,lambda,g);
            var after=Reference(output,lambda,null);
            if(template!=null)g=Project(g,template);
            Close(before.Sse,stats[h],"initial SSE");
            Close(after.Sse,stats[h+1],"final SSE");
            Close(Square(g),stats[h+2],"initial gradient");
            if(after.Objective>before.Objective+1e-10*(1+before.Objective)||stats[h+3]>steps||
               stats[h+4]<stats[h+3]+1||!double.IsFinite(after.Objective))throw new Exception("Objective or counters");
            if(steps==1){
                double slope=Square(g),alpha=Math.Min(1,1/Math.Sqrt(slope));
                int calls=1;
                var trial=new double[n];
                do{
                    for(int i=0;i<n;i++)trial[i]=input[i]-alpha*g[i];
                    calls++;
                    if(Reference(trial,lambda,null).Objective<=before.Objective-2e-4*alpha*slope)break;
                    alpha*=.5;
                }while(calls<61);
                for(int i=0;i<n;i++)Close(trial[i],output[i],"Armijo step");
                Close(calls,stats[h+4],"evaluations");
            }
        }
        Console.WriteLine($"r{r} count={count} steps={steps} accepted={stats[3]} calls={stats[4]} lambda={lambda} SSE={stats[0]:G7}->{stats[1]:G7} {ms:F3} ms");
        return x;
    }

    private static void Main(){
        var dll=NativeLibrary.Load(Path.Combine(AppContext.BaseDirectory,"matrix_discovery.dll"));
        NativeLibrary.SetDllImportResolver(typeof(RankGpu).Assembly,(name,_,_)=>name=="matrix_discovery"?dll:0);
        var rng=new Random(235);
        double[] RandomBatch(int r,int count) => Enumerable.Range(0,r*48*count).Select(_=>rng.NextDouble()-.5).ToArray();
        var data=RandomBatch(47,4);
        Array.Clear(data,16,16);
        for(int i=0;i<16;i++){data[48+i]*=25;data[64+i]/=25;}
        Check(data,47,1,0,.35);
        Check(data,47,24,1,.01);
        Check(data,47,4,0,0);
        Check(RandomBatch(49,2),49,15,1,.005);
        var x=Check(data,47,17,1,0,legacy:true);
        if(!x.SequenceEqual(Check(data,47,17,1,0)))throw new Exception("Legacy polish disagreement");
        using var doc=JsonDocument.Parse(File.ReadAllBytes("src/RankOrbitSeeds.json"));
        var exact=doc.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!.Select(v=>v/16d).ToArray();
        Close(0,Loss(exact),"exact seed");
        if(!exact.SequenceEqual(Check(exact,48,4,1,0)))throw new Exception("Changed exact solution");
        if(Loss(Check(exact,48,1,1,.001))<=0)throw new Exception("Penalty must move exact seed");
        var batch=Check(RandomBatch(47,256),47,64,1,1e-5);
        Check(batch,47,64,1,1e-8);
        foreach(string label in new[]{"SkewS3-47","Split-46"}){
            int r=int.Parse(label[^2..]);
            var t=LiveTemplate.Read(label,r);
            Check(t.Seed,r,1,1,1e-4,t);
            var old=Check(t.Seed,r,16,1,0,t,true);
            if(!old.SequenceEqual(Check(t.Seed,r,16,1,0,t)))throw new Exception("Legacy projection disagreement");
            var result=t.Search(t.Seed,123);
            var before=Reference(t.Seed,1e-7,null);
            var after=Reference(result.Best,1e-7,null);
            if(!(result.Ms>0&&after.Objective<=before.Objective+1e-9))throw new Exception(label);
            Console.WriteLine($"{label} 256 lanes SSE={before.Sse:G10}->{after.Sse:G10} objective={before.Objective:G10}->{after.Objective:G10} {result.Ms:F3} ms");
        }
        Console.WriteLine($"Maximum |GPU-CPU|/(1+|CPU|) for SSE={maxSseError:G4}, squared gradient={maxGradientError:G4}");
        Console.WriteLine("Polish controls passed.");
    }
}
