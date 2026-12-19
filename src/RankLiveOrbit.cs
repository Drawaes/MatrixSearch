using System.Buffers;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    [LibraryImport("matrix_discovery",EntryPoint="polish_projected_regularized")]
    private static partial int ProjectedDiscovery(double* data,double* stats,int rank,int count,int steps,
        int history,out float ms,int dim,int* offsets,int* index,double* weights,double lambda);

    private sealed record LiveTemplate(int Rank,int Dim,double[] Seed,int[] Offsets,int[] Index,double[] Weights)
    {
        public static LiveTemplate Read(string label,int rank){
            using var input=File.OpenRead($"tools/Discovery/GpuCatalog/templates/{label}.br");
            using var br=new BrotliStream(input,System.IO.Compression.CompressionMode.Decompress);
            var t=JsonSerializer.Deserialize<LiveTemplate>(br)!;
            int n=rank*48;
            if(t.Rank!=rank||t.Dim<1||t.Dim>n||t.Seed.Length!=n||t.Offsets.Length!=1+n+t.Dim||
                t.Offsets[0]!=0||t.Offsets[^1]!=t.Index.Length||t.Index.Length!=t.Weights.Length||
                !double.IsFinite(Loss(t.Seed)))throw new InvalidDataException(label);
            for(int i=0;i<t.Offsets.Length-1;i++){
                if(t.Offsets[i]>t.Offsets[i+1])throw new InvalidDataException(label);
                for(int h=t.Offsets[i];h<t.Offsets[i+1];h++)
                    if((uint)t.Index[h]>=(uint)(i<t.Dim?n:t.Dim)||!double.IsFinite(t.Weights[h]))throw new InvalidDataException(label);
            }
            t.Check(t.Seed);
            return t;
        }
        private void Check(double[] f){
            double[] y=new double[Dim];
            for(int i=0;i<Dim;i++)for(int k=Offsets[i];k<Offsets[i+1];k++)y[i]+=f[Index[k]]*Weights[k];
            for(int i=0;i<f.Length;i++){
                double z=0;
                for(int k=Offsets[Dim+i];k<Offsets[Dim+i+1];k++)z+=y[Index[k]]*Weights[k];
                if(!double.IsFinite(z)||Math.Abs(z-f[i])>1e-7*(1+Math.Abs(z)))throw new InvalidDataException("Orbit projection drift");
            }
        }
        private static void ValidateLoss(double expected,double reported){
            if(!double.IsFinite(expected)||!double.IsFinite(reported)||Math.Abs(expected-reported)>1e-8*(1+expected))
                throw new InvalidDataException("Orbit tensor loss mismatch");
        }
        private static double Objective(ReadOnlySpan<double> factors,double sse,double lambda){
            double penalty=0;
            for(int i=0;i<factors.Length;i+=48){
                double norm=TermNorm(factors,i);
                penalty+=norm*norm;
            }
            return sse+lambda*penalty;
        }
        public (double[] Best,double Ms) Search(double[] parent,int seed){
            const int count=256;
            const double finalLambda=1e-7;
            int n=Rank*48;
            if(parent.Length!=n)throw new InvalidDataException("Orbit parent size");
            using var batch=MemoryPool<double>.Shared.Rent(n*count);
            var data=batch.Memory.Span[..(n*count)];
            var first=new double[count*5];var stats=new double[count*5];
            var rng=new Random(seed);
            var y=new double[Dim];
            parent.CopyTo(data);
            for(int lane=1;lane<count;lane++){
                bool restart=lane>=count/2;
                double scale=restart?Math.Sqrt(n*.75/Dim):lane%2==0?.02:.12;
                for(int j=0;j<Dim;j++)y[j]=(rng.NextDouble()-.5)*scale;
                for(int i=0;i<n;i++){
                    double value=restart?0:parent[i];
                    for(int k=Offsets[Dim+i];k<Offsets[Dim+i+1];k++)value+=y[Index[k]]*Weights[k];
                    data[n*lane+i]=value;
                }
            }
            double parentLoss=Loss(parent),best=Objective(parent,parentLoss,finalLambda),ms=0;
            // Restart the curvature history when the objective changes. OrbitMs
            // accumulates the combined CUDA event time for this search.
            fixed(double* a=data,b=first,c=stats,w=Weights)fixed(int* o=Offsets,ix=Index){
                int rc=ProjectedDiscovery(a,b,Rank,count,64,1,out float elapsed,Dim,o,ix,w,1e-5);
                if(rc!=0)throw new Exception($"CUDA orbit optimization error {rc}");
                ms+=elapsed;
                ValidateLoss(parentLoss,first[0]);
                // Keep both trajectories if stronger regularization traded away
                // more tensor accuracy than the final penalty allows.
                if(Objective(data[..n],first[1],finalLambda)>best){
                    int worst=1;
                    for(int i=2;i<count;i++)if(first[5*i+1]>first[5*worst+1])worst=i;
                    parent.CopyTo(data[(worst*n)..]);
                    first[5*worst+1]=parentLoss;
                }
                rc=ProjectedDiscovery(a,c,Rank,count,64,1,out elapsed,Dim,o,ix,w,finalLambda);
                if(rc!=0)throw new Exception($"CUDA orbit optimization error {rc}");
                ms+=elapsed;
            }
            int winner=-1;
            for(int i=0;i<count;i++){
                ValidateLoss(first[5*i+1],stats[5*i]);
                double score=Objective(data.Slice(n*i,n),stats[5*i+1],finalLambda);
                if(!double.IsFinite(score))throw new InvalidDataException("Orbit objective");
                if(score<best){best=score;winner=i;}
            }
            var f=winner<0?(double[])parent.Clone():data.Slice(n*winner,n).ToArray();
            Check(f);
            ValidateLoss(Loss(f),winner<0?parentLoss:stats[5*winner+1]);
            return (f,ms);
        }
    }
}
