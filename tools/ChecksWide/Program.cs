using System.Numerics;
using System.Text.Json;
using Microsoft.Data.Sqlite;

internal static unsafe partial class RankGpu
{
    private static void Require(bool condition,string what)
    {
        if(!condition)throw new InvalidDataException(what);
    }

    // Build all sixteen rows independently of the subset join and device implementation.
    private static bool One(ulong[] words,int axis,ulong mask)
    {
        int u=(axis+1)%3*16,v=(axis+2)%3*16,first=0;
        for(int j=0;j<16;j++){
            int row=0;
            for(ulong m=mask;m!=0;m&=m-1){
                ulong x=words[BitOperations.TrailingZeroCount(m)];
                if(((x>>(u+j))&1)!=0)row^=(ushort)(x>>v);
            }
            if(row==0)continue;
            if(first!=0 && row!=first)return false;
            first=row;
        }
        return first!=0;
    }

    private static void Main(string[] args)
    {
        var doc=JsonDocument.Parse(File.ReadAllBytes("proofs/binary-circuit-3-4.json"));
        ulong[] terms=doc.RootElement.GetProperty("Vertex172").Deserialize<ulong[]>()!;
        long compared=0;
        for(int axis=0;axis<3;axis++){
            ulong[] masks=CircuitSupports.Generate(terms,axis,6342);
            Require(masks.Length>18473 && masks.SequenceEqual(CircuitSupports.Generate(terms,axis,6342)),"deterministic join");
            Require(masks.Distinct().Count()==masks.Length,"duplicate mask");
            Require(masks.Count(m=>BitOperations.PopCount(m)>=45)==18473,"incomplete dense support set");
            ulong[] expected=masks.Where(m=>One(terms,axis,m)).ToArray();
            var exact=ExactSupports.Find(terms,axis).ToHashSet();
            Require(masks.All(m=>exact.Contains(m)==One(terms,axis,m)),"exact enumeration vs independent row test");
            for(int trial=0;trial<6;trial++){
                var small=terms.Skip(trial).Take(14).ToArray();
                var check=ExactSupports.Find(small,axis);
                var brute=Enumerable.Range(1,(1<<14)-1).Select(m=>(ulong)m)
                    .Where(m=>BitOperations.PopCount(m)>=2 && One(small,axis,m));
                Require(check.ToHashSet().SetEquals(brute),"14-term enumeration");
            }
            var actual=LiveCircuitDevice.Search(terms,axis,masks);
            Require(expected.SequenceEqual(actual.Masks),"CPU/GPU disagreement");
            if(axis==2)Require(expected.Contains(CircuitSupports.All^8UL),"lost 3->4 exchange");
            compared+=masks.Length;
        }
        Console.WriteLine($"{compared} CPU and GPU rank decisions agree.");
        var walk=new LiveWalk();
        walk.InitializeGraph();
        string folder=Directory.CreateDirectory(Path.Combine("tmp","wide-"+Guid.NewGuid().ToString("N"))).FullName;
        walk.Graph.Open(folder);
        walk.Graph.Observe(-1,RankBinary.Expand(terms),false);
        if(args.Length!=0){
            using var db=new SqliteConnection(new SqliteConnectionStringBuilder{
                DataSource=args[0],Pooling=false,Mode=SqliteOpenMode.ReadOnly}.ToString());
            db.Open();
            using var q=db.CreateCommand();
            q.CommandText="""
                SELECT f FROM vertices v
                JOIN witnesses w ON w.b=v.id
                WHERE w.reverse=1 AND v.r=48 AND length(w.steps)>=11
                ORDER BY v.id LIMIT 192
                """;
            using var reader=q.ExecuteReader();
            while(reader.Read()){
                var x=System.Runtime.InteropServices.MemoryMarshal.Cast<byte,ulong>((byte[])reader[0]).ToArray();
                walk.Graph.Observe(-1,RankBinary.Expand(x),false);
            }
        }
        long rows=walk.Graph.Archived[48];
        void Batch(int round){
            walk.Graph.WideTick(round,false,walk.Pending);
            walk.Graph.WideTick(round,true,walk.Pending);
        }
        // An old sampled visit cannot stand in for an exhaustive check.
        string cs=new SqliteConnectionStringBuilder{DataSource=Path.Combine(folder,"quotient.sqlite"),Pooling=false}.ToString();
        using var archive=new SqliteConnection(cs);
        archive.Open();
        using var cmd=archive.CreateCommand();
        cmd.CommandText="""
            CREATE TABLE IF NOT EXISTS wide_queue(id INTEGER PRIMARY KEY,depth INTEGER,visits INTEGER DEFAULT 0);
            INSERT OR IGNORE INTO wide_queue SELECT id,3,1 FROM vertices WHERE r=48;
            """;
        cmd.ExecuteNonQuery();
        long Count(string sql){cmd.CommandText=sql;return (long)cmd.ExecuteScalar()!;}
        for(int i=0;i<(rows+31)/32;i++)Batch(48*i);
        var g=walk.Graph;
        Console.WriteLine($"roots={g.WideRoots} pivots={g.WidePivots}, extended={g.ExtendedPivots}, triples={g.TriplePivots}, chains={g.ChainAttempts}, exits after chains={g.ChainExits}, chain-only destinations={g.ChainOnly}, max depth={g.LongestChain}, verified supports={g.ExactSupportsFound}, device={g.ExactDeviceMs:F1}ms fallbacks={g.DeviceFallbacks}, expansion={g.ExpansionMs:F1}ms cache={g.CacheMs:F1}ms, exits={g.WideExits}, escapes={g.Escapes}, new profiles={g.NewSpanProfiles}, novel endpoints={g.NewEndpoints}");
        Require(g.WideRoots>=rows && g.ExactSupportsFound>0 && g.WideExits>0,"incomplete wide batch");
        Require(g.WidePivots>0 && g.RankOneSupports>0,"missing exchange");
        if(rows>100){
            Require(g.ExtendedPivots>0 && g.NoLocalRoots>0 && g.TriplePivots>0,"no extended search");
            Require(g.ChainAttempts>0 && g.LongestChain>=3 && g.ChangedSpaces>0,"no chains");
        }
        Require(Count("SELECT count(*) FROM exact_roots")==g.WideRoots,"cache size");
        Require(Count("SELECT count(*) FROM exact_roots WHERE length(masks)<>8*supports")==0,"mask length");
        Require(Count("SELECT count(*) FROM wide_queue WHERE visits<>2 AND depth=3")==0,"missed legacy root");
        cmd.CommandText="""
            SELECT v.f,e.masks FROM vertices v JOIN exact_roots e ON v.id=e.id ORDER BY v.id LIMIT 32
            """;
        using(var rd=cmd.ExecuteReader())while(rd.Read()){
            var x=System.Runtime.InteropServices.MemoryMarshal.Cast<byte,ulong>((byte[])rd[0]).ToArray();
            Array.Sort(x);
            var cached=System.Runtime.InteropServices.MemoryMarshal.Cast<byte,ulong>((byte[])rd[1]).ToArray();
            var cpu=Enumerable.Range(0,3).SelectMany(a=>ExactSupports.Find(x,a).Select(m=>m|((ulong)a<<48))).Order();
            Require(cached.SequenceEqual(cpu),"cached support set");
        }
        cmd.CommandText="""
            SELECT v.f,t.f,p.steps,p.n FROM exact_paths p JOIN vertices v ON p.a=v.id
            JOIN vertices t ON p.b=t.id ORDER BY p.n DESC LIMIT 128
            """;
        using(var rd=cmd.ExecuteReader())while(rd.Read()){
            var x=System.Runtime.InteropServices.MemoryMarshal.Cast<byte,ulong>((byte[])rd[0]).ToArray();
            var y=System.Runtime.InteropServices.MemoryMarshal.Cast<byte,ulong>((byte[])rd[1]).ToArray();
            Array.Sort(x);
            var moves=JsonSerializer.Deserialize<PairCircuit.Move[]>(rd.GetString(2))!;
            Require(moves.Count(m=>m.Kind=="exchange")==rd.GetInt32(3),"path depth");
            foreach(var step in moves)x=PairCircuit.Apply(x,step);
            PairCircuit.Check(x);
            Require(new LiveEquivalence(RankBinary.Expand(x)).Equivalent(new LiveEquivalence(RankBinary.Expand(y))),"wrong endpoint");
        }
        for(int i=0;i<15;i++)g.Select(i);
        Require(g.WalkSpanProfiles>0,"no resident profile");
        Require(g.SpanStarts>0,"no profile selection");
        g.Dispose();
        var frozen=JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(walk))!;
        frozen.InitializeGraph();
        frozen.Graph.Open(folder);
        frozen.Graph.WideTick(99999,false,frozen.Pending);
        frozen.Graph.WideTick(99999,true,frozen.Pending);
        Require(frozen.Graph.WideRoots>=g.WideRoots && Count("SELECT count(*) FROM exact_roots")==frozen.Graph.WideRoots,"resume");
        Require(Count("SELECT count(*) FROM wide_queue WHERE visits>2")==0,"resurveyed completed parent");
        frozen.Graph.Dispose();
        Console.WriteLine("Span-guided selection and checkpoint restart passed.");
    }
}
