using System.Diagnostics;
using System.Numerics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        private sealed record PreparedCircuit(long Id,ulong[] Root,int Seed,ulong[][] Masks,string Profile);
        private sealed record Exit(PairCircuit.Move Move,PairCircuit.Route Leave);
        private sealed record Evaluated(PreparedCircuit Input,List<Exit> Exits,Dictionary<string,ulong[]> Candidates,
            int Tested,int Extended,int Joins,int WithSupport,int WithoutLocal);
        private Task<PreparedCircuit>? preparing;
        private Task<Evaluated>? reducing;
        private long nextWide;
        public long SupportTests {get;set;}
        public long JoinedTests {get;set;}
        public long RankOneSupports {get;set;}
        public long WidePivots {get;set;}
        public long ExtendedPivots {get;set;}
        public long JoinedPivots {get;set;}
        public long NoLocalRoots {get;set;}
        public long Escapes {get;set;}
        public long WideExits {get;set;}
        public double CircuitMs {get;set;}

        private object WideSummary()=>new{
            WideRoots,wideSize,SupportTests,JoinedTests,RankOneSupports,WidePivots,ExtendedPivots,
            JoinedPivots,NoLocalRoots,Escapes,WideExits,CircuitMs,spanKinds,NewSpanProfiles,WalkSpanProfiles,SpanStarts
        };

        private static PreparedCircuit PrepareCircuit(long id,ulong[] root,int seed)
        {
            PairCircuit.Check(root);
            var masks=new ulong[3][];
            for(int a=0;a<3;a++)
                masks[a]=CircuitSupports.Generate(root,a,unchecked(seed+104729*a));
            return new(id,root,seed,masks,LiveSpan.Profile(root));
        }

        // Every accepted support gets a fresh CPU factorization in Apply.
        // Try different supports before spending more work on a single one.
        private static Evaluated Evaluate(PreparedCircuit input,ulong[][] hits)
        {
            var root=input.Root;
            bool isolated=!PairCircuit.Descents(root).Any();
            List<(int Axis,ulong Mask)> choices=[];
            for(int a=0;a<3;a++)foreach(var mask in hits[a])choices.Add((a,mask));
            var random=new Random(input.Seed);
            random.Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(choices));
            var active=choices.OrderBy(t=>BitOperations.PopCount(t.Mask)>=47).Take(32).ToArray();
            List<Exit> exits=[];
            Dictionary<string,ulong[]> candidates=[];
            HashSet<string> endpoints=[];
            int tested=0,extended=0,joined=0;
            // Prioritize varied moves and bound duplicate-pivot work per parent.
            int perMask=Math.Max(2,96/Math.Max(1,active.Length));
            foreach(var (a,mask) in active){
                int start=random.Next(48),taken=0;
                for(int step=0;step<48 && taken<perMask;step++){
                    int i=(start+step)%48;
                    if((mask&(1UL<<i))==0)continue;
                    ulong rest=mask^(1UL<<i);
                    bool unique=true;
                    for(ulong m=rest;m!=0;m&=m-1){
                        int j=BitOperations.TrailingZeroCount(m);
                        if(((root[i]^root[j])>>(16*a)&65535)==0){unique=false;break;}
                    }
                    if(!unique)continue;
                    var move=new PairCircuit.Move("exchange",a,i,Mask:mask);
                    ulong[] middle=PairCircuit.Apply(root,move);
                    int width=BitOperations.PopCount(mask);
                    tested++;
                    taken++;
                    if(width<=46)extended++;
                    if(width<=44)joined++;
                    if(taken==1 && candidates.Count<3){
                        var profile=LiveSpan.Profile(middle);
                        if(profile!=input.Profile)candidates.TryAdd(profile,middle);
                    }
                    foreach(var path in PairCircuit.Descents(middle)){
                        var key=Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(path.End.AsSpan()));
                        if(!endpoints.Add(key))continue;
                        PairCircuit.Check(path.End);
                        exits.Add(new(move,path));
                    }
                }
            }
            return new(input,exits,candidates,tested,extended,joined,choices.Count,isolated?1:0);
        }

        private void Consume(Evaluated result,Queue<LiveWalk.Hit> pending)
        {
            var input=result.Input;
            using var tx=db!.BeginTransaction();
            SampleWalkSpan();
            TrackSpan(input.Profile,input.Id);
            foreach(var (key,terms) in result.Candidates)
                if(TrackSpan(key,0,terms))NewSpanProfiles++;
            // Cold roots may have no short inverse descent. Record a verified
            // forward exit even then. Never infer a return edge to the root.
            HashSet<long> destinations=[];
            foreach(var hit in result.Exits){
                long to=ClassOf(hit.Leave.End,pending);
                if(!destinations.Add(to))continue;
                var op=hit.Move;
                using var save=Query("INSERT OR IGNORE INTO wide_exits VALUES($p0,$p1,$p2,$p3,$p4,$p5)",
                    input.Id,to,op.Axis,(long)op.Mask,op.I,JsonSerializer.Serialize(hit.Leave.Steps));
                WideExits+=save.ExecuteNonQuery();
            }
            using var done=Query("UPDATE wide_queue SET visits=visits+1 WHERE id=$p0",input.Id);
            done.ExecuteNonQuery();
            tx.Commit();
            WideRoots++;
            WidePivots+=result.Tested;
            ExtendedPivots+=result.Extended;
            JoinedPivots+=result.Joins;
            RankOneSupports+=result.WithSupport;
            NoLocalRoots+=result.WithoutLocal;
            if(result.WithoutLocal!=0 && destinations.Count>0)Escapes++;
        }

        // The CPU prepares subset joins and verifies descents on private
        // arrays. Only this dispatch thread accesses the GPU or graph writer.
        public (double Ms,double Wall,double Reward) WideTick(long round,bool finish,Queue<LiveWalk.Hit> pending)
        {
            if(db==null || (!finish && round<nextWide && preparing==null && reducing==null))return default;
            long start=Stopwatch.GetTimestamp(),prior=NewEndpoints,diverse=NewSpanProfiles;
            double ms=0;
            if(reducing!=null && (finish || reducing.IsCompleted)){
                Consume(reducing.GetAwaiter().GetResult(),pending);
                reducing=null;
            }
            if(reducing==null && preparing!=null && (finish || preparing.IsCompleted)){
                var input=preparing.GetAwaiter().GetResult();
                preparing=null;
                var hits=new ulong[3][];
                for(int a=0;a<3;a++){
                    var output=LiveCircuitDevice.Search(input.Root,a,input.Masks[a]);
                    hits[a]=output.Masks;
                    ms+=output.Ms;
                    SupportTests+=input.Masks[a].Length;
                    JoinedTests+=input.Masks[a].Length-CircuitSupports.Dense.Length;
                }
                CircuitMs+=ms;
                if(finish)Consume(Evaluate(input,hits),pending);
                else reducing=Task.Run(()=>Evaluate(input,hits));
            }
            if(!finish && preparing==null && reducing==null && round>=nextWide){
                nextWide=round+8;
                if(NextWide() is {} next){
                    int seed=unchecked((int)next.Id*1640531527+next.Visits*15485863);
                    preparing=Task.Run(()=>PrepareCircuit(next.Id,next.Terms,seed));
                }
            }
            return (ms,Stopwatch.GetElapsedTime(start).TotalMilliseconds,
                2*(NewEndpoints-prior)+(NewSpanProfiles>diverse?.002:0));
        }
    }
}
