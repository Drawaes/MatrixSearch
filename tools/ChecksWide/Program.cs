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
        for(int i=0;i<rows;i++)Batch(10*i);
        var g=walk.Graph;
        Console.WriteLine($"roots={g.WideRoots} pivots={g.WidePivots}, extended={g.ExtendedPivots}, joined={g.JoinedPivots}, exits={g.WideExits}, escapes={g.Escapes}, new profiles={g.NewSpanProfiles}, novel endpoints={g.NewEndpoints}");
        Require(g.WideRoots==rows && g.JoinedTests>0 && g.WideExits>0,"incomplete wide batch");
        Require(g.WidePivots>0 && g.RankOneSupports>0,"missing exchange");
        if(rows>100)Require(g.ExtendedPivots>0 && g.NoLocalRoots>0,"no extended search");
        for(int i=0;i<15;i++)g.Select(i);
        Require(g.WalkSpanProfiles>0,"no resident profile");
        Require(g.SpanStarts>0,"no profile selection");
        g.Dispose();
        var frozen=JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(walk))!;
        frozen.InitializeGraph();
        frozen.Graph.Open(folder);
        frozen.Graph.WideTick(99999,false,frozen.Pending);
        frozen.Graph.WideTick(99999,true,frozen.Pending);
        Require(frozen.Graph.WideRoots==rows+1,"resume");
        frozen.Graph.Dispose();
        Console.WriteLine("Span-guided selection and checkpoint restart passed.");
    }
}
