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
            var changed=Neighborhood.Orient(original,17);
            Require(!original.SequenceEqual(changed) && RankBinary.Exact(changed,4) &&
                eq.Equivalent(new(changed)),"basis action");
            Console.WriteLine($"basis depth 3 layers={string.Join(',',raw.Layers)}");
            var folder=Directory.CreateDirectory(Path.Combine("tmp","R7Sat",Guid.NewGuid().ToString("N"))).FullName;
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
            for(int depth=3;depth<=6;depth++){
                for(int side=0;side<2;side++){
                    long round=graph.reversePass*100000;
                    long start=Stopwatch.GetTimestamp();
                    long previous=graph.witnessedPaths;
                    graph.Survey(round,false,pending);
                    var batch=graph.job!.GetAwaiter().GetResult();
                    double work=Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    Require(graph.origin!=graph.target && graph.target!=0 && batch.Visit.Depth==depth &&
                        batch.Visit.Layers[depth]>0,$"depth={depth} origin={graph.origin} target={graph.target} actual={batch.Visit.Depth} layers={string.Join(',',batch.Visit.Layers)} endpoints={graph.Nodes.Count(n=>n.Rank==47)}");
                    if(depth==3 && side==0){
                        // Simulate an independent insertion after the worker's snapshot.
                        graph.Observe(-1,RankBinary.Expand(batch.Visit.Results[0].Terms),false);
                    }
                    do{
                        long mark=Stopwatch.GetTimestamp();
                        graph.Survey(++round,false,pending);
                        ticks.Add(Stopwatch.GetElapsedTime(mark).TotalMilliseconds);
                    }while(graph.readySurvey!=null);
                    long added=graph.witnessedPaths-previous;
                    if(depth==3 && side==0)Require(added>128 && graph.Archived[48]==added,"distinct reverse retention");
                    Console.WriteLine($"depth={depth} {graph.origin}->{graph.target} layers={string.Join(',',batch.Visit.Layers)} candidates={batch.Index.Length} new={added} worker={work:F1} ms total={Stopwatch.GetElapsedTime(start).TotalMilliseconds:F1} ms");
                }
            }
            ticks.Sort();
            Console.WriteLine($"ticks={ticks.Count} p50={ticks[ticks.Count/2]:F3} p95={ticks[95*ticks.Count/100]:F3} max={ticks[^1]:F3} ms");
            long replayed=0;
            using(var cmd=graph.Query("""
                SELECT s.root,w.steps,w.back,v.f FROM witnesses w JOIN scans s ON w.scan=s.id
                JOIN vertices v ON w.b=v.id WHERE w.reverse=1
                """))
            using(var reader=cmd.ExecuteReader()){
                while(reader.Read()){
                    var root=MemoryMarshal.Cast<byte,ulong>((byte[])reader[0]).ToArray();
                    var x=root;
                    foreach(var move in DecodeSteps((byte[])reader[1]))x=Neighborhood.Apply(x,move);
                    Neighborhood.Replay(x,new(root,DecodeSteps((byte[])reader[2])));
                    if(!MemoryMarshal.AsBytes(x.AsSpan()).SequenceEqual((byte[])reader[3]))
                        Require(new LiveEquivalence(Decode((byte[])reader[3])).Equivalent(new(RankBinary.Expand(x))),"wrong witness class");
                    if(replayed++%256==0)Require(RankBinary.Exact(RankBinary.Expand(x),4),"independent tensor replay");
                }
            }
            Require(replayed==graph.witnessedPaths && graph.Nodes.Count<=3,"archive/checkpoint separation");
            graph.Dispose();
            var final=JsonSerializer.SerializeToUtf8Bytes(graph);
            Require(final.Length<checkpoint.Length+8192,"checkpoint growth");
            using var resumed=JsonSerializer.Deserialize<LiveQuotient>(final)!;
            resumed.Initialize([]);
            resumed.Open(folder);
            Require(resumed.witnessedPaths==replayed && resumed.reversePass==8,"restart");
            Console.WriteLine($"replayed={replayed} vertices={resumed.Archived.Sum()} routes={resumed.Connections} checkpoint={final.Length} DB={new FileInfo(Path.Combine(folder,"quotient.sqlite")).Length}");
            var duplicate=PrepareSurvey(resumed.db!.DataSource,1,original,other,3,0,1);
            Require(duplicate.Index.Length==0,"repeat queued previously witnessed classes");

            // The first split can be merged back. This also exercises
            // forward priority, suppression and the synchronous finish path.
            resumed.Observe(2,original,true);
            resumed.Survey(1000000,false,pending);
            resumed.Survey(1000000,true,pending);
            Require(resumed.Surveys==9 && resumed.ReverseSurveys==8 &&
                resumed.Scalar("SELECT count(*) FROM witnesses WHERE reverse=0 AND b=1")==1,"missing forward witness");
            using(var cmd=resumed.Query("""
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
        }
    }
}
