using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private static void RequireScaled(bool condition,string message)
    {
        if(!condition)throw new InvalidDataException(message);
    }

    private static int[] SchoolScaled(int q)
    {
        var x=new int[64*48];
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<4;k++){
            int t=48*(16*i+4*j+k);
            x[t+4*i+j]=x[t+16+4*j+k]=1;
            x[t+32+4*k+i]=q;
        }
        return x;
    }

    private static void CheckDigits(int q)
    {
        var x=SchoolScaled(q);
        RequireScaled(LiveScaled.Extend(x,q,new()) is {} proof && Exact(proof),"school");
        x[32]^=1;
        RequireScaled(LiveScaled.Extend(x,q,new())==null,"corrupt input");

        // The triangular basis change preserves T. The two planted errors
        // cancel in one row. No single repair decreases the error count.
        x=SchoolScaled(q);
        x[17]=1;
        x[48+32]=-q;
        x[34]=x[48+34]=q;
        RequireScaled(LiveScaled.Inspect(x,q,out _,out _)==1,"paired fixture");
        var y=LiveScaled.RepairDigit(x,q,2,new(12))!;
        RequireScaled(y!=null && LiveScaled.Residual(y,q,2*q).All(v=>v==0) &&
            x.Zip(y).Count(p=>p.First!=p.Second)>=2,"coordinated repair");

        var even=SchoolScaled(q);
        even[0]=2;
        var unit=LiveScaled.RepairDigit(even,q,0,new(1));
        RequireScaled(unit!=null && (unit[0]&1)==1 &&
            LiveScaled.Residual(unit,q,2*q).All(v=>v==0),"even derivative");

        // A negative input sign is invisible modulo 2q. One more digit
        // recovers the required negative output sign.
        x=SchoolScaled(q);
        x[0]=-1;
        var lane=new LiveScaled.Lane();
        LiveScaled.Enqueue(lane,x,2*q,q);
        LiveScaled.Enqueue(lane,x,2*q,q);
        RequireScaled(lane.Pending.Count==1,"duplicate lift");
        RequireScaled(LiveScaled.Advance(lane,q,42)==null && lane.Digits>0 &&
            lane.HighestModulus==4*q && lane.Pending.Count>=2,"digit advance");
        lane=JsonSerializer.Deserialize<LiveScaled.Lane>(JsonSerializer.Serialize(lane))!;
        RequireScaled(LiveScaled.Advance(lane,q,17) is {} result && Exact(result),"resumed proof");
        lane.Pending[0].X[32]^=1;
        try{
            LiveScaled.Advance(lane,q,7);
            throw new Exception("corrupt checkpoint accepted");
        }
        catch(InvalidDataException){}
        if(q>=4){
            var early=new LiveScaled.Lane();
            var damaged=SchoolScaled(q);
            damaged[32]+=2;
            LiveScaled.Enqueue(early,damaged,2,q);
            RequireScaled(LiveScaled.Advance(early,q,0)==null && early.DigitRepairs>0 &&
                early.DeletionBest==0 && early.Liftable>0,"early joint repair");
            RequireScaled(LiveScaled.Advance(early,q,0) is {} verified && Exact(verified),"repaired exact");
        }
        Console.WriteLine($"q={q} exact, paired, odd-step, checkpoint and corruption controls passed");
    }

    private static void CheckJoint(int rank)
    {
        var rng=new Random(rank);
        var x=Enumerable.Range(0,48*rank).Select(_=>rng.Next(5)==0?1:0).ToArray();
        var planted=Array.ConvertAll(x,v=>v+2*rng.Next(2));
        var target=LiveScaled.Residual(planted,2,4);
        var rhs=LiveScaled.Residual(x,2,4).Zip(target,(a,b)=>(a-b)&3).ToArray();
        var reference=LiftCorrections(x,2,2,supplied:rhs,directions:0)!;
        var compact=LiveScaled.JointCorrections(x,rhs,2,47)!;
        RequireScaled(reference[0].SequenceEqual(compact.Select(v=>v&1)),"joint reference mismatch");
        for(int bit=1;bit<=4;bit<<=1){
            var y=x.Select((v,i)=>v+((compact[i]&bit)==0?0:2)).ToArray();
            RequireScaled(LiveScaled.Residual(y,2,4).SequenceEqual(target),"joint replay");
        }
        var watch=Stopwatch.StartNew();
        for(int j=0;j<5;j++)LiveScaled.JointCorrections(x,rhs,2,j);
        Console.WriteLine($"Rank {rank} planted Jacobian three-branch mean {watch.Elapsed.TotalMilliseconds/5:F3} ms");
    }

    // CPU-only test double for winner selection. Score the unmodified
    // templates by the original full residual, independently of Inspect.
    private static void Shortlist(LiveScaled.Batch b,int rank,int q)
    {
        int n=48*rank,count=b.Plan.Length;
        var copy=b.Data.AsSpan(0,n*b.Templates).ToArray();
        var scores=new int[b.Templates];
        for(int t=0;t<scores.Length;t++){
            var x=Array.ConvertAll(copy.AsSpan(n*t,n).ToArray(),v=>(int)v);
            var r=LiveScaled.Residual(x,q,2*q);
            RequireScaled(HasProducts(x) && r.All(v=>(v&1)==0),"binary invariant");
            scores[t]=r.Count(v=>v!=0);
            RequireScaled(scores[t]==LiveScaled.Inspect(x,q,out _,out _),"residual mismatch");
        }
        Array.Fill(b.Scores,4097);
        for(int g=0;g<8;g++){
            int lo=g<6?g*b.Cuts/6:b.Cuts+(g-6)*(count-b.Cuts)/2;
            int hi=g<6?(g+1)*b.Cuts/6:b.Cuts+(g-5)*(count-b.Cuts)/2;
            if(lo==hi)continue;
            int winner=Enumerable.Range(lo,hi-lo).MinBy(i=>scores[b.Plan[i]]);
            b.Scores[winner]=scores[b.Plan[winner]];
            copy.AsSpan(n*b.Plan[winner],n).CopyTo(b.Data.AsSpan(winner*n,n));
        }
    }

    private static void CheckPopulation()
    {
        var scaled=new LiveScaled();
        for(int round=0;round<26;round++)
            for(int k=0;k<6;k++){
                int q=2<<(k%3),rank=47-k/3;
                var lane=scaled.Lanes[k];
                int seed=round*6+k;
                var batch=scaled.Prepare(lane,rank,k%3,64,seed);
                Shortlist(batch,rank,q);
                int old=lane.DeletionBest;
                LiveScaled.Collect(lane,rank,q,batch,seed);
                RequireScaled(lane.DeletionBest<=old && lane.Deleted.Count<=12,"population bound");
            }
        string json=JsonSerializer.Serialize(scaled);
        scaled=JsonSerializer.Deserialize<LiveScaled>(json)!;
        Console.WriteLine($"Checkpoint {json.Length} characters");
        for(int k=0;k<6;k++){
            var lane=scaled.Lanes[k];
            int rank=47-k/3,q=2<<(k%3);
            Console.WriteLine($"rank={rank} q={q} population={lane.Deleted.Count} best={lane.DeletionBest} reused={lane.Reused} coordinated={lane.Coordinated} joint={lane.DigitRepairs} obstructed={lane.Obstructions}");
            RequireScaled(lane.Deleted.Count>0 && lane.Deleted[0].Errors==lane.DeletionBest && lane.Reused>0,"deleted checkpoint");
            var batch=scaled.Prepare(lane,rank,k%3,64,k);
            RequireScaled(batch.Reused>0 && batch.Plan[0]==0 &&
                lane.Deleted[0].Data.Select(b=>(sbyte)b).SequenceEqual(batch.Data.Take(rank*48)),"retained template");
            foreach(var e in lane.Deleted){
                var x=Array.ConvertAll(e.Data,v=>(int)(sbyte)v);
                RequireScaled(LiveScaled.Residual(x,q,2*q).Count(v=>v!=0)==e.Errors,"stored residual");
            }
        }
        var legacy=JsonSerializer.Deserialize<LiveScaled.Lane>("""{"DeletionBest":6,"Best":40,"Trials":500}""")!;
        RequireScaled(legacy.Deleted.Count==0 && legacy.Pending.Count==0 && legacy.DeletionBest==6,"legacy lane");
        var corrupt=scaled.Prepare(legacy,47,0,64,42);
        Shortlist(corrupt,47,2);
        corrupt.Scores[Array.FindIndex(corrupt.Scores,v=>v<4097)]++;
        try{
            LiveScaled.Collect(legacy,47,2,corrupt,42);
            throw new Exception("corrupt score accepted");
        }
        catch(InvalidDataException){}

        for(int idx=0;idx<3;idx++){
            var sl=scaled.Lanes[idx];
            int templates=0;
            const int runs=40;
            var watch=Stopwatch.StartNew();
            for(int j=0;j<runs;j++)templates+=scaled.Prepare(sl,47,idx,1024,j).Templates;
            double elapsed=watch.Elapsed.TotalMilliseconds/runs;
            Console.WriteLine($"q={2<<idx} 1024 proposals mean preparation {elapsed:F3} ms, templates {templates/runs}, upload {templates/runs*47*48+4096} bytes, normal readback {8*(64*48+8)} bytes");
        }
    }

    private static void CheckDevice(int q)
    {
        // Several modular zeros force the complete readback path. All rows
        // must be replayable, including those outside the winning strata.
        const int count=32,n=64*48;
        var data=new sbyte[count*n];
        var plan=new int[count];
        var scores=new int[count];
        var x=SchoolScaled(q);
        for(int j=0;j<n;j++)data[j]=(sbyte)x[j];
        fixed(sbyte* d=data)fixed(int* p=plan,s=scores)
            RequireScaled(ScaledPopulation(d,p,s,64,count,1,count,q,2,23,out _)==0,"native population");
        RequireScaled(scores[0]==0 && scores[8]==0,"lost zeros");
        for(int j=0;j<count;j++){
            var y=Array.ConvertAll(data.AsSpan(n*j,n).ToArray(),v=>(int)v);
            var r=LiveScaled.Residual(y,q,2*q);
            int errors=r.Count(v=>v!=0);
            RequireScaled(r.All(v=>(v&1)==0) && scores[j]==(errors>0 && !HasProducts(y)?4097:errors),"device replay");
        }
    }

    private static void Main(string[] args)
    {
        foreach(int q in new[]{2,4,8})CheckDigits(q);
        CheckJoint(46);
        CheckJoint(47);
        CheckPopulation();
        if(!args.Contains("--gpu"))return;
        foreach(int q in new[]{2,4,8})CheckDevice(q);
        var scaled=new LiveScaled();
        for(int visit=0;visit<6;visit++)for(int slot=0;slot<2;slot++){
            var (ms,proof,_)=scaled.Step(slot,visit,101+visit,64);
            RequireScaled(ms>=0 && (proof==null || Exact(proof)),"GPU step");
        }
        Console.WriteLine(JsonSerializer.Serialize(scaled.Summary()));
    }
}
