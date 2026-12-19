using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private static void Main(string[] args)
    {
        static void Check(bool ok,string why)
        {
            if (!ok) throw new InvalidDataException(why);
        }
        if(args.Contains("--layouts")){
            foreach(int rank in new[]{47,46})
            for(int i=0;i<2*OrbitLayouts.Length;i++){
                string label=OrbitLabel(i,rank);
                var t=LiveTemplate.Read(label,rank);
                var r=t.Search(t.Seed,242+i);
                Check(r.Ms>0 && Loss(r.Best)<=Loss(t.Seed)+1e-9 && NormRatio(r.Best)<=4096,label);
                Console.WriteLine($"{label}: {Loss(t.Seed):G6} -> {Loss(r.Best):G6} ({r.Ms:F1} ms)");
            }
            return;
        }
        var walk=new LiveWalk();
        walk.InitializeGraph();
        var graph=walk.Graph;
        Check(graph.InitialClasses==5 && graph.Nodes.Count==5,"reference partition");
        string folder=Directory.CreateDirectory(Path.Combine("tmp","graph-"+Guid.NewGuid().ToString("N"))).FullName;
        graph.Open(folder);
        int[] f=graph.Nodes[0].Expand();
        int[] rotated=f.Chunk(48).Reverse().SelectMany(t=>t.Skip(16).Concat(t.Take(16))).ToArray();
        Check(!graph.Observe(0,rotated,true) && graph.Nodes.Count==5 && graph.Returns==1,"rotated duplicate");
        var bad=(int[])f.Clone();
        bad[16]^=1;
        try { graph.Observe(0,bad,true); throw new Exception("corrupted sum admitted"); }
        catch (InvalidDataException) { }
        // Add cancelling pairs. These have repeated terms, unlike the seed list.
        int[] pair=[.. f,.. f[..48],.. f[..48]];
        graph.Observe(0,pair,false);
        graph.Observe(0,pair,false);
        Check(graph.Nodes.Count==6 && graph.Nodes[0].Next[5]==2 && graph.NewEdges==1,"edge counts");
        Check(!graph.Observe(5,f,true) && graph.Descents==1,"obstructed descent");
        bool branched=false;
        for(int i=0;i<24;i++){
            var (id,x)=graph.Select(i);
            Check(x.SequenceEqual(graph.Nodes[id].Expand()),"selection");
            branched|=id==5;
            Check(graph.SuggestedDepth(id) is >=0 and <=2,"invalid depth");
        }
        Check(branched,"no intermediate selected");
        var rng=new Random(82);
        for (int i=0;i<300;i++)
        {
            int[] extra=Enumerable.Range(0,48).Select(_=>rng.Next(2)).ToArray();
            extra[0]=extra[16]=extra[32]=1;
            graph.Observe(0,[..f,..extra,..extra],false);
        }
        Check(graph.Replacements>0 && graph.Nodes.Count==261,"frontier limit");
        Check(graph.Nodes[0].Next.Values.Sum()==257,"recycled edge ownership");
        Check(graph.Trials.Sum()==24 && graph.Trials.Count(n=>n>0)>=3,"policy coverage");
        long edges=graph.NewEdges,vertices=graph.Archived.Sum();
        Check(vertices==306 && graph.ArchivedEdges==303,"persistent counts");
        graph.Dispose();
        var clone=JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.SerializeToUtf8Bytes(walk))!;
        clone.InitializeGraph();
        Check(clone.Graph.Nodes.Count==graph.Nodes.Count &&
            clone.Graph.Select(42).Factors.SequenceEqual(graph.Select(42).Factors),"resume graph");
        clone.Graph.Open(folder);
        clone.Graph.Observe(0,pair,false);
        Check(clone.Graph.Archived.Sum()==vertices && clone.Graph.NewEdges==edges &&
            clone.Graph.Reentries>0 && clone.Graph.ArchivedEdges==303,"duplicate after eviction");
        clone.Graph.Dispose();
        Check(!clone.Graph.Observe(0,rotated,true),"checkpoint obstruction");
        Console.WriteLine("Graph controls passed including 48 seeds, rotations, corruption, repeated terms, recycling and resume.");

        var ancestry=new LiveAllocation();
        var root=Link(new(47,1,0,0,0,"a",10,new double[47*48]),null,"live ALS seed");
        var mid=Link(root with {Round=2},root,"regularized GPU L-BFGS");
        ancestry.Attribute(Link(mid with {Round=3},mid,"QR projection"),-1,.1);
        Check(ancestry.CpuRecords==1 && ancestry.Assisted[2]>0 && ancestry.Assisted[4]>0 &&
            ancestry.Assisted.Sum()<=.5,"delayed credit");
        var school=new double[96*64];
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<4;k++){
            int t=96*(16*i+4*j+k);
            school[t+4*i+j]=school[t+16+4*j+k]=school[t+80+4*k+i]=1;
        }
        Check(LiveBorder.Replay(school).Loss==0,"polynomial identity");
        school[80]+=.1;
        var damaged=LiveBorder.Replay(school);
        var repaired=LiveBorder.Search(new double[64*48],damaged,41,2);
        Check(damaged.Loss>.009 && repaired.Loss<1e-9 && LiveBorder.Replay(repaired.Coefficients).Loss==repaired.Loss,
            "polynomial alternating solve");
        school[32]=1;
        Check(LiveBorder.Replay(school).Constant==1,"constant term ignored");
        Console.WriteLine("CPU ancestry and polynomial controls passed.");
        var modulus=System.Numerics.BigInteger.Pow(5,16);
        var integral=new System.Numerics.BigInteger[48*64];
        for(int t=0;t<64;t++){
            for(int k=0;k<48;k++)
                integral[t*48+k]=(int)school[96*t+k+(k<32?0:48)];
        }
        integral[32]=1;
        for(int t=0;t<64*48;t+=48)for(int j=0;j<4;j++){
            integral[t+j]+=17*integral[t+4+j];
            integral[t+32+4*j+1]=Canon(integral[t+32+4*j+1]-17*integral[t+32+4*j],modulus);
        }
        var framed=PrimeFrame(integral,5,modulus);
        Check(RecoverPrime(framed,5,modulus)!=null,"projective lift");
        Array.Clear(framed,0,16);
        Check(RecoverPrime(framed,5,modulus)==null,"corrupt lift");
        Console.WriteLine("Projective lift controls passed.");
        var budget=new LiveAllocation();
        double[] durations=[80,5,128,100,55,36];
        int[] count=new int[6];
        for(int i=0;i<6000;i++){
            int k=budget.Next(false);
            count[k]++;
            budget.Charge(k,durations[k],durations[k]*1.3,k==2?.5:0);
        }
        Check(count.All(n=>n>0) && budget.Windows>0 && budget.Targets[2]>21,"reward or starvation");
        Check(Math.Abs(budget.Targets.Sum()-100)<1e-8 && budget.Credit.All(v=>Math.Abs(v)<300),"allocation deficit");
        var resume=JsonSerializer.Deserialize<LiveAllocation>(JsonSerializer.SerializeToUtf8Bytes(budget))!;
        Check(budget.Next(false)==resume.Next(false),"allocation resume");
        for(int i=0;i<2500;i++){
            int k=resume.Next(true);
            Check(k>0,"promoted walk");
            resume.Charge(k,durations[k],durations[k],0);
        }
        Check(Math.Abs(resume.Targets.Sum()-100)<1e-8 && resume.Targets[0]==0,"promoted budget");
        Console.WriteLine("Adaptive allocation controls passed including simulated unequal kernels, promotion and resume.");
    }
}
