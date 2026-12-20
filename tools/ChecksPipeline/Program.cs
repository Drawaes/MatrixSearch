using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private static void CheckPipeline(bool ok,string reason)
    {
        if(!ok)throw new InvalidDataException(reason);
    }

    private sealed partial class LiveState
    {
        public static void PipelineControl(Candidate[] leaders,int slot,bool gpu)
        {
            LiveState state=new();
            try{
                for(int turn=0;turn<4;turn++){
                    int round=1000+turn;
                    state.Visits[slot]=round*400;
                    state.StartAnalysis(slot,411+turn,leaders);
                    List<Candidate> fresh=[];
                    state.CollectAnalysis(slot,round,fresh,true);
                    var stats=state.Branches[slot];
                    CheckPipeline(stats.Calls==turn+1 && state.Portfolios[slot].Selected==turn+1 && state.Tracks[slot].Dispatches>0,"lost dispatch");
                    CheckPipeline(fresh.All(x=>x.Rank==47-slot && NormRatio(x.Factors)<=4096 &&
                        Math.Abs(x.Loss-Loss(x.Factors))<1e-12),"finite replay");
                    using var snapshot=JsonDocument.Parse(JsonSerializer.SerializeToUtf8Bytes(state.ResearchSummary()));
                    var resumed=state.Freeze();
                    state.Dispose();
                    state=resumed;
                    var portfolio=state.Portfolios[slot];
                    CheckPipeline(portfolio.Entries.Count>=3 && portfolio.Entries.Sum(e=>e.Visits)==turn+1,
                        "trajectory history after resume");
                    CheckPipeline(portfolio.Entries.Select(e=>e.Key).Distinct().Count()==portfolio.Entries.Count,
                        "duplicate trajectory");
                    var parents=state.PolishParents(slot,leaders);
                    CheckPipeline(state.BranchStarts.OfType<Candidate>().All(c=>parents.Any(p=>
                        Fingerprint(p.Factors)==Fingerprint(c.Factors))),"lost seed after restart");
                    int pending=state.BranchStarts.OfType<Candidate>().Count();
                    var f=parents.SelectMany(p=>p.Factors).ToArray();
                    var losses=parents.Select(p=>p.Loss).ToArray();
                    state.MeasureBranchPolish(slot,parents,losses,f,leaders[0].Factors.Length);
                    CheckPipeline(!state.BranchStarts.OfType<Candidate>().Any(),"duplicate queue");
                    CheckPipeline(state.Branches[slot].GpuGains.Count==0,"equal loss credited");
                    Console.WriteLine($"rank {47-slot} turn {turn} track={state.Tracks[slot].Samples.Length} pending={pending} group={stats.LastGroup.Length} models={stats.Models} poles={stats.PoleTrials} joint={stats.JointWins} skipped={stats.Skipped} ms={stats.CpuWallMs:F1}");
                }
                var result=state.Branches[slot];
                CheckPipeline(result.Groups>0 && result.PoleTrials>0 && result.NullTrials>0 &&
                    result.GpuStarts.Count>0 && result.Models>0,"missing branch");
                var bank=state.Portfolios[slot];
                CheckPipeline(bank.Crossings==4 && bank.ArcSteps>0 && bank.ArcAccepted>0,
                    "missing crossing or arclength correction");
                if(gpu){
                    for(int i=0;i<3;i++){
                        List<Candidate> batch=[];
                        double ms=state.TrajectoryBatch(slot,1010+i,11+i,leaders,batch);
                        CheckPipeline(ms>0 && batch.Count>0 && batch.All(c=>NormRatio(c.Factors)<=4096 &&
                            Math.Abs(c.Loss-Loss(c.Factors))<1e-12),"trajectory CUDA replay");
                    }
                    var d=bank.Device;
                    CheckPipeline(d.Batches==3 && d.Lanes.Sum()==384 && d.Gains.All(n=>n>0)
                        && d.GroupMasks>0 && d.Joint>0,"missing CUDA mode");
                    Console.WriteLine(JsonSerializer.Serialize(d));
                }
                // A saturated population may not discard the seed of a job
                // in progress. A different source identity is not a new rank.
                var anchor=leaders.MinBy(c=>c.Loss)!;
                for(int i=0;i<50;i++){
                    var f=anchor.Factors.ToArray();
                    f[i]+=(i+1)*1e-6;
                    for(int j=0;j<f.Length;j++)f[j]*=.999;
                    bank.Admit(anchor with{Factors=f,Loss=Loss(f),Trace=null},[]);
                }
                CheckPipeline(bank.Entries.Count==PoolSize && bank.Entries.Any(e=>e.Arc.Accepted>0),
                    "capacity or trajectory retention");
                foreach(var fit in state.PoleFits.OfType<LiveBorder.Fit>())
                    CheckPipeline(double.IsFinite(LiveBranch.FormalError(fit)),"nonfinite pole fit");
            }finally{state.Dispose();}
        }
    }

    private static void Main(string[] args)
    {
        // Analytic polynomial in a narrow scale window, including a held-out point.
        double[] t=[1,1.01,1.018,1.04,1.05];
        var f=t.Select(x=>Enumerable.Repeat(1+2*x-3*x*x+4*x*x*x,48).ToArray()).ToArray();
        var coefficients=LiveFamily.Interpolate(f,t,3);
        for(int j=0;j<4;j++)
            CheckPipeline(Math.Abs(coefficients[48*j]-new[]{1,2,-3,4}[j])<1e-7,"local QR basis");
        if(args.Length==0)return;
        using var stream=new FileStream(args[0],FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete);
        using var doc=JsonDocument.Parse(stream);
        var all=doc.RootElement.GetProperty("Live").GetProperty("Leaders").Deserialize<Candidate?[]>()!;
        foreach(int slot in new[]{0,1})
            LiveState.PipelineControl(all.OfType<Candidate>().Where(c=>c.Rank==47-slot).ToArray(),slot,args.Contains("--gpu"));
    }
}
