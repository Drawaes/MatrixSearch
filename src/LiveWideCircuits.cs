using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        private const int ExactBatch=32, WriteLimit=4;
        private Task<Expansion[]>? reducing;
        private Expansion[]? exactReady;
        private int consumed;
        public double CacheMs {get;set;}
        public double ExactDeviceMs {get;set;}
        private long nextWide;
        // Preserve the sampled-search counters across old checkpoints.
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
        public long ExactBatches {get;set;}
        public long ExactSupportsFound {get;set;}
        public long TriplePivots {get;set;}
        public long ChainAttempts {get;set;}
        public long ChangedSpaces {get;set;}
        public long ChainExits {get;set;}
        public long ChainOnly {get;set;}
        public int LongestChain {get;set;}
        public long DeviceFallbacks {get;set;}
        public double ExpansionMs {get;set;}

        private object WideSummary()=>new{
            WideRoots,wideSize,SupportTests,JoinedTests,RankOneSupports,WidePivots,ExtendedPivots,
            JoinedPivots,NoLocalRoots,Escapes,WideExits,CircuitMs,spanKinds,NewSpanProfiles,WalkSpanProfiles,SpanStarts,
            exactCount,pending=Math.Max(0,wideSize-exactCount),ExactBatches,ExactSupportsFound,TriplePivots,
            ChainAttempts,ChangedSpaces,ChainExits,ChainOnly,LongestChain,DeviceFallbacks,ExpansionMs,CacheMs,ExactDeviceMs,
            diversity=DiversitySummary()
        };

        private void Consume(Expansion result,Queue<LiveWalk.Hit> pending)
        {
            var input=result.Root;
            SampleWalkSpan();
            TrackSpan(result.Profile,input.Id);
            foreach(var (key,terms) in result.Starts)
                if(TrackSpan(key,0,terms))NewSpanProfiles++;
            HashSet<long> direct=[],all=[];
            HashSet<(long,int)> routes=[];
            foreach(var hit in result.Exits){
                long to=ClassOf(hit.Leave.End,pending);
                int n=hit.Path.Length;
                if(!routes.Add((to,n)))continue;
                all.Add(to);
                var steps=hit.Path.Concat(hit.Leave.Steps).ToArray();
                // Replay every stored witness from the archived parent. The
                // final representative may differ by an allowed basis change.
                var state=input.Terms;
                foreach(var move in steps)state=PairCircuit.Apply(state,move);
                if(!state.SequenceEqual(hit.Leave.End))throw new InvalidDataException("Exact path replay");
                using var save=Query("INSERT INTO exact_paths VALUES($p0,$p1,$p2,$p3)",
                    input.Id,to,n,JsonSerializer.Serialize(steps));
                save.ExecuteNonQuery();
                if(n>1){
                    ChainExits++;
                    continue;
                }
                direct.Add(to);
                var op=hit.Path[0];
                using var legacy=Query("INSERT OR IGNORE INTO wide_exits VALUES($p0,$p1,$p2,$p3,$p4,$p5)",
                    input.Id,to,op.Axis,(long)op.Mask,op.I,JsonSerializer.Serialize(hit.Leave.Steps));
                WideExits+=legacy.ExecuteNonQuery();
            }
            using var cache=Query("INSERT INTO exact_roots VALUES($p0,$p1,$p2,$p3)",
                input.Id,result.Packed.Length,all.Count,MemoryMarshal.AsBytes(result.Packed.AsSpan()).ToArray());
            cache.ExecuteNonQuery();
            using var done=Query("UPDATE wide_queue SET visits=visits+1,complete=1 WHERE id=$p0 AND complete=0",input.Id);
            if(done.ExecuteNonQuery()!=1)throw new InvalidDataException("Duplicate exact parent");
            WideRoots++;
            WidePivots+=result.Pivots;
            ExtendedPivots+=result.Extended;
            TriplePivots+=result.Triple;
            RankOneSupports+=result.Packed.Length;
            ExactSupportsFound+=result.Packed.Length;
            ChainAttempts+=result.Chains;
            ChangedSpaces+=result.Changed;
            LongestChain=Math.Max(LongestChain,result.Longest);
            ChainOnly+=all.Count-direct.Count;
            if(result.Isolated){
                NoLocalRoots++;
                if(all.Count>0)Escapes++;
            }
        }

        private long launched;
        private void Complete(Queue<LiveWalk.Hit> pending,bool finish)
        {
            if(reducing!=null){
                exactReady=reducing.GetAwaiter().GetResult();
                reducing=null;
                ExpansionMs+=Stopwatch.GetElapsedTime(launched).TotalMilliseconds;
                consumed=0;
            }
            if(exactReady==null)return;
            // Bound synchronous classification and SQLite work. The GPU
            // uses a larger batch so that most warps have work to do.
            long start=Stopwatch.GetTimestamp();
            int end=finish?exactReady.Length:Math.Min(consumed+WriteLimit,exactReady.Length);
            using var tx=db!.BeginTransaction();
            for(int j=consumed;j<end;j++)Consume(exactReady[j],pending);
            tx.Commit();
            exactCount+=end-consumed;
            consumed=end;
            if(end==exactReady.Length){
                exactReady=null;
                ExactBatches++;
            }
            CacheMs+=Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }

        // Enumeration runs on the dispatch thread. Bound the asynchronous
        // CPU work and keep the sole SQLite writer on that same thread.
        public (double Ms,double Wall,double Reward) WideTick(long round,bool finish,Queue<LiveWalk.Hit> pending)
        {
            if(db==null || (!finish && (round<nextWide && reducing==null && exactReady==null || reducing is { IsCompleted:false })))
                return default;
            long start=Stopwatch.GetTimestamp(),prior=NewEndpoints,diverse=NewSpanProfiles;
            double ms=0;
            Complete(pending,finish);
            if(!finish && exactReady==null && round>=nextWide){
                nextWide=round+48;
                var batch=NextWide(ExactBatch);
                if(batch.Length>0){
                    long fallbacks=LiveCircuitDevice.Fallbacks;
                    var output=LiveCircuitDevice.Enumerate(batch.Select(r=>r.Terms).ToArray());
                    ms=output.Ms;
                    CircuitMs+=ms;
                    ExactDeviceMs+=ms;
                    DeviceFallbacks+=LiveCircuitDevice.Fallbacks-fallbacks;
                    launched=Stopwatch.GetTimestamp();
                    reducing=Task.Run(()=>{
                        var results=new Expansion[batch.Length];
                        Parallel.For(0,batch.Length,new ParallelOptions{MaxDegreeOfParallelism=3},
                            i=>results[i]=Explore(batch[i],output.Masks,3*i));
                        return results;
                    });
                }
            }
            return (ms,Stopwatch.GetElapsedTime(start).TotalMilliseconds,
                2*(NewEndpoints-prior)+(NewSpanProfiles>diverse?.002:0));
        }
    }
}
