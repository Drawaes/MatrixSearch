using System.Diagnostics;
using System.Text.Json;
using State=LiveContinuation.State;

static void Check(bool ok,string why)
{
    if(!ok)throw new InvalidDataException(why);
}

static State Dispatch(State prior,double[] anchor,string lineage)
{
    var saved=JsonSerializer.Serialize(prior);
    var latest=prior.Latest?.ToArray();
    var original=anchor.ToArray();
    var timer=Stopwatch.StartNew();
    var s=LiveContinuation.Advance(prior,anchor,lineage,1);
    timer.Stop();
    Check(saved==JsonSerializer.Serialize(prior) && original.SequenceEqual(anchor)
        && (latest==null?prior.Latest==null:latest.SequenceEqual(prior.Latest!)),"input mutation");
    Check(!ReferenceEquals(s,prior) && !ReferenceEquals(anchor,s.Anchor),"alias");
    Check(s.Lineage==lineage && s.Dispatches==prior.Dispatches+1,"dispatch");
    long attempts=s.Attempts-prior.Attempts,accepted=s.Accepted-prior.Accepted;
    Check(attempts is >=0 and <=6 && accepted>=0 && accepted<=attempts,"work budget");
    var samples=s.Samples;
    Check(samples.Length<=21 && s.Anchor.SequenceEqual(samples[s.Lower.Points.Length]),"sample bounds");
    Check(accepted==0?s.Latest==null:s.Latest!=null && samples.Any(p=>p.SequenceEqual(s.Latest))
        && !prior.Samples.Any(p=>p.SequenceEqual(s.Latest)),"stale latest");
    double last=0,baseline=LiveBorder.FamilyError(s.Anchor),best=baseline;
    var zeros=new double[s.Anchor.Length];
    foreach(var y in samples){
        double norm=LiveFamily.Norm(y);
        Check(y.Length==anchor.Length && norm>last && norm<=4096,"norm bounds or order");
        last=norm;
        double e=LiveQR.Replay(y,zeros);
        Check(e<=3.9*baseline+1e-11 && Math.Abs(e-LiveBorder.FamilyError(y))<1e-10,"residual replay");
        best=Math.Min(best,e);
        if(y==s.Anchor)continue;
        // Preserve signed directions at the same term index, including after
        // a change of input gauge. Each output term has three equal lengths.
        for(int i=0;i<y.Length;i+=16){
            double xx=0,yy=0,xy=0;
            for(int j=i;j<i+16;j++){
                xx+=s.Anchor[j]*s.Anchor[j];yy+=y[j]*y[j];xy+=s.Anchor[j]*y[j];
            }
            Check(xy>.9*Math.Sqrt(xx*yy),"term order or sign");
            Check(Math.Abs(Math.Pow(yy,1.5)/LiveFamily.Weight(y,i/48*48)-1)<1e-10,"balance");
        }
    }
    Console.WriteLine($"rank {anchor.Length/48}, {timer.ElapsedMilliseconds} ms, {accepted}/{attempts} accepted, " +
        $"norms {string.Join(", ",samples.Select(p=>LiveFamily.Norm(p).ToString("F1")))}, best relative {best:G6}");
    return s;
}

static State CollectTiers(State s)
{
    // A slower CPU may need several dispatches under the wall-clock cap.
    for(int j=0;j<5;j++){
        double previous=double.PositiveInfinity;
        int tiers=0;
        foreach(var y in s.Samples.Reverse()){
            double norm=LiveFamily.Norm(y);
            if(previous>1.075*norm){previous=norm;tiers++;}
        }
        if(tiers>=5)return s;
        if(s.Lower.Done && s.Upper.Done)break;
        s=Dispatch(s,s.Anchor,s.Lineage);
    }
    throw new InvalidDataException("insufficient distinct scales for degree three");
}

if(args.Length==0){
    var empty=new State();
    var restored=JsonSerializer.Deserialize<State>(JsonSerializer.Serialize(empty))!;
    Check(restored.Samples.Length==0 && restored.Latest==null,"empty track");
    try{
        LiveContinuation.Advance(restored,new double[46*48],"empty",1);
        throw new InvalidDataException("zero anchor accepted");
    }catch(ArgumentException){ }
    Console.WriteLine("Empty track and invalid anchor checks passed. Supply a checkpoint to test trajectories.");
    return;
}
using var input=File.OpenRead(args[0]);
using var checkpoint=JsonDocument.Parse(input);
State prior=new();
foreach(int rank in new[]{47,46}){
    var leaders=checkpoint.RootElement.GetProperty("Live").GetProperty("Leaders").EnumerateArray()
        .Where(c=>c.ValueKind==JsonValueKind.Object && c.GetProperty("Rank").GetInt32()==rank)
        .Select(c=>c.GetProperty("Factors").Deserialize<double[]>()!).OrderBy(LiveFamily.Norm).ToArray();
    var interior=leaders.MinBy(x=>Math.Abs(LiveFamily.Norm(x)-768))!;
    var first=CollectTiers(Dispatch(prior,interior,"interior"));
    Check(first.Anchor.SequenceEqual(interior) && first.Lower.Points.Length>0 && first.Upper.Points.Length>0,"bidirectional");
    var cubic=LiveFamily.Search(first.Samples,1,3,0,2,tracked:true);
    Check(cubic!=null && double.IsFinite(cubic.Diagnostics.ValidationError),"cubic family fit");
    var restored=JsonSerializer.Deserialize<State>(JsonSerializer.Serialize(first))!;
    Check(restored.Latest==null && first.Samples.Zip(restored.Samples).All(p=>p.First.SequenceEqual(p.Second)),"checkpoint");
    var resumed=Dispatch(restored,leaders[0],"interior");
    Check(resumed.Accepted>first.Accepted && resumed.Reanchors==first.Reanchors
        && first.Samples.All(x=>resumed.Samples.Any(y=>y.SequenceEqual(x))),"resume from weaker leader");
    var strongest=leaders.MinBy(LiveBorder.FamilyError)!;
    var restarted=CollectTiers(Dispatch(resumed,strongest,"interior"));
    Check(restarted.Reanchors==resumed.Reanchors+1 && restarted.Anchor.SequenceEqual(strongest),"stronger anchor");
    if(LiveFamily.Norm(strongest)>4095)Check(restarted.Upper.Done && restarted.Upper.Points.Length==0,"upper cap");

    var changed=new double[interior.Length];
    for(int t=0;t<rank;t++)for(int i=0;i<48;i++)
        changed[48*t+i]=interior[48*(rank-1-t)+i]*(i<16?-4:i<32?.5:-.5);
    var other=CollectTiers(Dispatch(restarted,changed,"permuted"));
    Check(other.Anchor.SequenceEqual(changed) && other.Reanchors==restarted.Reanchors+1,"lineage reset");
    other.Upper.Step=other.Lower.Step=.001;
    var blocked=Dispatch(other,changed,"permuted");
    Check(blocked.Latest==null && blocked.Upper.Done && blocked.Lower.Done,"no feasible step");
    var retry=Dispatch(blocked,leaders[0],"permuted");
    Check(retry.Anchor.SequenceEqual(leaders[0]) && retry.Reanchors==blocked.Reanchors+1,"stagnant reset");
    prior=first;
    var corrupt=interior.ToArray();
    corrupt[0]=double.NaN;
    foreach(var bad in new[]{interior[..(45*48)],new double[rank*48],corrupt}){
        try{LiveContinuation.Advance(first,bad,"bad",0);throw new InvalidDataException("accepted invalid input");}
        catch(ArgumentException){ }
    }
}
Console.WriteLine("Continuation checks passed.");
