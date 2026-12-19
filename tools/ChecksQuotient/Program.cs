using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private static void Main()
    {
        static void Check(bool ok,string why)
        {
            if (!ok) throw new InvalidDataException(why);
        }
        var walk=new LiveWalk();
        walk.InitializeGraph();
        var graph=walk.Graph;
        Check(graph.InitialClasses==5 && graph.Nodes.Count==5,"reference partition");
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
        var clone=JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.SerializeToUtf8Bytes(walk))!;
        clone.InitializeGraph();
        Check(clone.Graph.Nodes.Count==graph.Nodes.Count &&
            clone.Graph.Select(42).Factors.SequenceEqual(graph.Select(42).Factors),"resume graph");
        Check(!clone.Graph.Observe(0,rotated,true),"checkpoint obstruction");
        Console.WriteLine("Graph controls passed including 48 seeds, rotations, corruption, repeated terms, recycling and resume.");

        var budget=new LiveAllocation();
        double[] durations=[80,5,128,100,55];
        int[] count=new int[5];
        for(int i=0;i<6000;i++){
            int k=budget.Next(false);
            count[k]++;
            budget.Charge(k,durations[k],durations[k]*1.3,k==2?.5:0);
        }
        Check(count.All(n=>n>0) && budget.Windows>0 && budget.Targets[2]>29,"reward or starvation");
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
