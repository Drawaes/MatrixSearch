using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        internal static void CheckBridges()
        {
            static void Require(bool condition,string why)
            {
                if(!condition)throw new InvalidDataException(why);
            }
            var original=RankBinary.Read("upstream/schemes/schemes/known/alpha_tensor/factorizations_f2.npz",4,47);
            using var seeds=JsonDocument.Parse(File.ReadAllBytes("results/discovery-audit/Segre/binary.json"));
            LiveEquivalence eq=new(original);
            var other=seeds.RootElement.GetProperty("seeds").EnumerateArray()
                .Select(s=>s.Deserialize<int[]>()!).First(f=>!eq.Equivalent(new(f)));
            var raw=Neighborhood.Explore(original,true);
            Require(raw.Results.Length>128 && raw.Results.Length==raw.Layers.Sum(),"lost reverse states");
            ulong[] split=Neighborhood.Apply(raw.Root,raw.Results.First(x=>x.Steps.Length==2).Steps[0]);
            var probe=Forward(17,RankBinary.Expand(split),5,17,eq,true);
            Require(probe.Visit.Reducible[0]==1 && probe.Visit.Layers[1]>0 && probe.Returns>0 &&
                probe.Visit.DetourFlips>0,
                "no flip beyond immediate inverse reduction");
            var keep=Forward(17,RankBinary.Expand(split),5,17,new(other),true);
            Require(keep.Visit.Results.Any(p=>eq.Equivalent(new(RankBinary.Expand(p.Terms)))),
                "different endpoint filtered as return");
            var changed=Neighborhood.Orient(original,17);
            Require(!original.SequenceEqual(changed) && RankBinary.Exact(changed,4) &&
                eq.Equivalent(new(changed)),"basis action");
            Console.WriteLine($"basis depth 3 layers={string.Join(',',raw.Layers)}");
            var folder=Directory.CreateDirectory(Path.Combine("tmp","R9Sat",Guid.NewGuid().ToString("N"))).FullName;
            var graph=new LiveQuotient();
            graph.Initialize([original,other]);
            graph.Open(folder);
            graph.Observe(0,other,true);
            using(var cmd=graph.Query("INSERT INTO bridges VALUES(1,2); INSERT INTO paths VALUES(1,2,0,'[]')"))
                cmd.ExecuteNonQuery();
            graph.Dispose();
            var checkpoint=JsonSerializer.SerializeToUtf8Bytes(graph);
            graph=JsonSerializer.Deserialize<LiveQuotient>(checkpoint)!;
            graph.Initialize([]);
            graph.Open(folder);
            Require(graph.Connections==0 && graph.legacyConnections==1 && graph.legacyPaths==1,"legacy reachability");
            Queue<LiveWalk.Hit> pending=new();
            List<double> ticks=[];
            for(int depth=6;depth<=11;depth++){
                for(int side=0;side<2;side++){
                    long round=graph.reversePass*100000;
                    long start=Stopwatch.GetTimestamp();
                    long previous=graph.witnessedPaths;
                    Require(graph.ScheduleReverse(graph.db!.DataSource),"no endpoint");
                    var batch=graph.job!.GetAwaiter().GetResult().Pages.Single();
                    double work=Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    Require(graph.origin!=graph.target && graph.target!=0 && graph.orientation!=graph.goalOrientation &&
                        batch.Visit.Depth==depth && batch.Visit.Layers.Skip(4).Sum()>0,
                        $"depth={depth} origin={graph.origin} target={graph.target} actual={batch.Visit.Depth} layers={string.Join(',',batch.Visit.Layers)} endpoints={graph.Nodes.Count(n=>n.Rank==47)}");
                    if(depth==6 && side==0){
                        // Simulate an independent insertion after the worker's snapshot.
                        graph.Observe(-1,RankBinary.Expand(batch.Visit.Results[0].Terms),false);
                    }
                    do{
                        long mark=Stopwatch.GetTimestamp();
                        graph.Survey(++round,false,pending);
                        ticks.Add(Stopwatch.GetElapsedTime(mark).TotalMilliseconds);
                    }while(graph.readySurvey!=null);
                    long added=graph.witnessedPaths-previous;
                    if(depth==6 && side==0)Require(added>0 && graph.Archived[48]==added,"distinct reverse retention");
                    Console.WriteLine($"depth={depth} {graph.origin}->{graph.target} layers={string.Join(',',batch.Visit.Layers)} candidates={batch.Index.Length} new={added} worker={work:F1} ms total={Stopwatch.GetElapsedTime(start).TotalMilliseconds:F1} ms");
                }
            }
            ticks.Sort();
            Console.WriteLine($"ticks={ticks.Count} p50={ticks[ticks.Count/2]:F3} p95={ticks[95*ticks.Count/100]:F3} max={ticks[^1]:F3} ms");
            long replayed=0;
            int[] lengths=new int[12];
            using(var cmd=graph.Query("""
                SELECT s.root,w.steps,w.back,v.f FROM witnesses w JOIN scans s ON w.scan=s.id
                JOIN vertices v ON w.b=v.id WHERE w.reverse=1
                """))
            using(var reader=cmd.ExecuteReader()){
                while(reader.Read()){
                    var root=MemoryMarshal.Cast<byte,ulong>((byte[])reader[0]).ToArray();
                    var x=root;
                    var steps=DecodeSteps((byte[])reader[1]);
                    foreach(var move in steps)x=Neighborhood.Apply(x,move);
                    lengths[steps.Length]++;
                    Require(steps.Length>=4 && Neighborhood.Changed(root,x)>=3,"shallow state archived");
                    Neighborhood.Replay(x,new(root,DecodeSteps((byte[])reader[2])));
                    if(!MemoryMarshal.AsBytes(x.AsSpan()).SequenceEqual((byte[])reader[3]))
                        Require(new LiveEquivalence(Decode((byte[])reader[3])).Equivalent(new(RankBinary.Expand(x))),"wrong witness class");
                    if(replayed++%256==0)Require(RankBinary.Exact(RankBinary.Expand(x),4),"independent tensor replay");
                }
            }
            Require(replayed>0 && graph.VirtualReverse>0 && replayed==graph.witnessedPaths && graph.Nodes.Count<=3,
                "archive/checkpoint separation");
            Require(lengths.Skip(6).Sum()>0,"no deep proofs");
            Console.WriteLine($"stored depths={string.Join(',',lengths)} virtual={graph.VirtualReverse}");
            Require(graph.Scalar("SELECT count(*) FROM descent_queue")==graph.Archived[48],"live descent ingestion");
            // Emulate an archive created before the alternative queue existed.
            using(var old=graph.Query("DROP TRIGGER queue_descent; DROP TABLE descent_queue;"))old.ExecuteNonQuery();
            graph.Dispose();
            var final=JsonSerializer.SerializeToUtf8Bytes(graph);
            Require(final.Length<checkpoint.Length+8192,"checkpoint growth");
            using var resumed=JsonSerializer.Deserialize<LiveQuotient>(final)!;
            resumed.Initialize([]);
            resumed.Open(folder);
            Require(resumed.witnessedPaths==replayed && resumed.reversePass==12 &&
                resumed.Scalar("SELECT count(*) FROM descent_queue WHERE done=0")==resumed.Archived[48],"restart/backfill");
            Console.WriteLine($"replayed={replayed} vertices={resumed.Archived.Sum()} routes={resumed.Connections} checkpoint={final.Length} DB={new FileInfo(Path.Combine(folder,"quotient.sqlite")).Length}");
            var duplicate=PrepareSurvey(resumed.db!.DataSource,1,original,other,6,0,1);
            Require(duplicate.Index.Length==0,"repeat queued previously witnessed classes");

            long oldest=resumed.Scalar("SELECT min(id) FROM structural_descents");
            resumed.Survey(2000000,false,pending);
            var alternative=resumed.job!.GetAwaiter().GetResult();
            Require(resumed.direction==Direction.Alternative && alternative.Pages.First().Origin==oldest,"oldest root starved");
            resumed.Survey(2000000,true,pending);
            Require(resumed.DetourFlips>0 &&
                resumed.Scalar("SELECT count(*) FROM descent_queue WHERE done>=9")==alternative.Pages.Length &&
                resumed.Scalar("SELECT count(*) FROM witnesses f JOIN descent_queue d ON f.a=d.id WHERE f.reverse=0 AND f.b=d.source")==0,
                "source returns escaped");
            Console.WriteLine($"alternative roots={alternative.Pages.Length} returns={resumed.SourceReturns} detour flips={resumed.DetourFlips} worker={alternative.WorkerMs:F1} ms");

            // A separate archive has no reverse witness to suppress the
            // direct merge. Keep the regular forward replay control.
            using var forward=new LiveQuotient();
            forward.Initialize([original]);
            forward.Open(Directory.CreateDirectory(Path.Combine(folder,"forward")).FullName);
            forward.Observe(0,RankBinary.Expand(raw.Results[0].Terms),false);
            forward.Observe(1,original,true);
            forward.Survey(0,false,pending);
            forward.Survey(0,true,pending);
            Require(forward.Surveys==1 && forward.ReverseSurveys==0 &&
                forward.Scalar("SELECT count(*) FROM witnesses WHERE reverse=0 AND b=1")==1,"missing forward witness");
            using(var cmd=forward.Query("""
                SELECT s.root,w.steps FROM witnesses w JOIN scans s ON s.id=w.scan
                WHERE w.reverse=0 AND w.b=1
                """))
            using(var reader=cmd.ExecuteReader()){
                Require(reader.Read(),"forward scan missing");
                var x=MemoryMarshal.Cast<byte,ulong>((byte[])reader[0]).ToArray();
                foreach(var move in DecodeSteps((byte[])reader[1]))x=Neighborhood.Apply(x,move);
                Require(eq.Equivalent(new(RankBinary.Expand(x))) && x.Length==47,"forward replay");
            }

            // Test only the directed SQL join on synthetic keys. Roll
            // back all fixtures, including the synthetic meeting rows.
            using(var transaction=resumed.db!.BeginTransaction()){
                using var fixture=resumed.Query("""
                    INSERT INTO witnesses VALUES(-1,-10,1,-1,NULL,NULL),(-2,-10,1,-1,NULL,NULL),
                       (-1,-11,1,-1,NULL,NULL),(-11,2,0,-1,NULL,NULL);
                    """);
                fixture.ExecuteNonQuery();
                resumed.origin=-2;
                resumed.JoinWitness(-10,true,48);
                resumed.origin=-11;
                resumed.JoinWitness(2,false,47);
                Require(resumed.Scalar("SELECT count(*) FROM witnessed_bridges WHERE via=-10 AND inverse=1")==2 &&
                    resumed.Scalar("SELECT count(*) FROM witnessed_bridges WHERE via=-11 AND a=-1 AND b=2 AND inverse=0")==1,
                    "directed joins");
                transaction.Rollback();
            }
            Console.WriteLine("Forward replay and synthetic directed joins passed.");

            // Synthetic keys exercise only migration and indexed queue
            // selection. They never enter the replay or scheduler controls.
            using var archive=new LiveQuotient();
            archive.Open(Directory.CreateDirectory(Path.Combine(folder,"migration")).FullName);
            using(var setup=archive.Query("""
                DROP TRIGGER queue_descent;
                DROP TABLE descent_queue;
                WITH RECURSIVE ids(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM ids WHERE x<59000)
                INSERT INTO witnesses SELECT 1,x+1,1,1,zeroblob(5+3*(x%8)),zeroblob(11) FROM ids;
                INSERT INTO survey_queue VALUES(2,48,1,0,0),(60002,48,2,0,1);
                """))setup.ExecuteNonQuery();
            long begin=Stopwatch.GetTimestamp();
            archive.PrepareDescents();
            double elapsed=Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
            Require(archive.Scalar("SELECT count(*) FROM descent_queue WHERE done=0")==59000 &&
                archive.Scalar("SELECT id FROM survey_queue WHERE done=0")==60002,"legacy queue migration");
            using(var upgrade=archive.Query("""
                INSERT INTO descent_queue(id,source,span) VALUES(60003,0,0);
                INSERT INTO witnesses VALUES(1,60003,1,2,zeroblob(5),zeroblob(11));
                INSERT INTO witnesses VALUES(2,60003,1,3,zeroblob(5),zeroblob(11));
                """))upgrade.ExecuteNonQuery();
            Require(archive.Scalar("SELECT source FROM descent_queue WHERE id=60003")==1,"legacy witness upgrade");
            using(var mark=archive.Query("UPDATE descent_queue SET done=6 WHERE id=2"))mark.ExecuteNonQuery();
            archive.PrepareDescents();
            Require(archive.Scalar("SELECT count(*) FROM descent_queue WHERE done=0")==59000,"completed roots requeued");
            Console.WriteLine($"synthetic backfill 59000 rows={elapsed:F1} ms");
            // Simulate the previous queue policy. The large shallow tail
            // must not participate in either scheduling or indexed seeks.
            using(var shallow=archive.Query("""
                DROP INDEX structural_fifo;
                DROP INDEX structural_deep;
                DROP VIEW structural_descents;
                UPDATE descent_queue SET done=7 WHERE span>=14;
                WITH RECURSIVE ids(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM ids WHERE x<100000)
                INSERT INTO descent_queue SELECT 100000+x,1,5,0 FROM ids;
                """))shallow.ExecuteNonQuery();
            long oldCount=archive.Scalar("SELECT count(*) FROM descent_queue");
            long proofCount=archive.Scalar("SELECT count(*) FROM witnesses");
            begin=Stopwatch.GetTimestamp();
            archive.PrepareDescents();
            double indexMs=Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
            long eligible=archive.Scalar("SELECT count(*) FROM structural_descents");
            Require(oldCount==archive.Scalar("SELECT count(*) FROM descent_queue") &&
                proofCount==archive.Scalar("SELECT count(*) FROM witnesses") && eligible==36875 &&
                archive.Scalar("SELECT count(*) FROM structural_descents WHERE span<14")==0,
                "shallow backlog migration");
            using(var mark=archive.Query("UPDATE descent_queue SET done=9 WHERE span>=14"))mark.ExecuteNonQuery();
            Require(archive.Scalar("SELECT EXISTS(SELECT 1 FROM structural_descents)")==0,"stale work still active");
            Console.WriteLine($"indexed {eligible}/{oldCount} rows in {indexMs:F1} ms");

            // Give reverse a large advantage and check both the gain per
            // second preference and the deadline for the lower-rate arms.
            foreach(var stats in archive.SurveyRates){stats.Batches=1;stats.Last=3;stats.Seconds=1;}
            archive.SurveyRates[0].Gain=10;
            archive.SurveyRates[0].Seconds=10;
            archive.SurveyRates[1].Gain=5;
            Require(archive.Priority(Direction.Reverse,false)>archive.Priority(Direction.Forward,false),
                "gain not normalized by time");
            archive.SurveyRates[2].Gain=1;
            double hot=archive.Priority(Direction.Alternative,true);
            archive.SurveyRates[2].HomeFraction=1;
            Require(archive.Priority(Direction.Alternative,true)<hot,"source repeats not penalized");
            archive.SurveyRates[2].HomeFraction=0;
            for(int i=0;i<60;i++){
                var selected=Enum.GetValues<Direction>().MaxBy(k=>archive.Priority(k,true));
                var stat=archive.SurveyRates[(int)selected];
                stat.Batches++;
                stat.Last=i+4;
                Require(archive.SurveyRates.All(s=>i+4-s.Last<=6),"survey starvation");
            }
            Console.WriteLine($"scheduler batches={string.Join(',',archive.SurveyRates.Select(s=>s.Batches-1))}");
        }
    }
}
