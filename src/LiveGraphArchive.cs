using Microsoft.Data.Sqlite;
using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient : IDisposable
    {
        private SqliteConnection? db;
        public long[] Archived {get;set;}=new long[65];
        public long ArchivedEdges {get;set;}
        public long Reentries {get;set;}
        public long Recalled {get;set;}
        public long[] Trials {get;set;}=new long[18];
        public double[] Yield {get;set;}=new double[18];
        private int active=-1,arm;

        public void Dispose(){db?.Dispose();db=null;}

        private SqliteCommand Query(string sql,params object[] args)
        {
            var cmd=db!.CreateCommand();
            cmd.CommandText=sql;
            for(int i=0;i<args.Length;i++)cmd.Parameters.AddWithValue("$p"+i,args[i]);
            return cmd;
        }

        public void Open(string directory)
        {
            if(db!=null)return;
            db=new(new SqliteConnectionStringBuilder{DataSource=Path.Combine(directory,"quotient.sqlite"),Pooling=false}.ToString());
            db.Open();
            using(var init=Query("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                CREATE TABLE IF NOT EXISTS vertices(id INTEGER PRIMARY KEY,r INTEGER,s TEXT,f BLOB);
                CREATE INDEX IF NOT EXISTS signature ON vertices(s);
                CREATE TABLE IF NOT EXISTS edges(a INTEGER,b INTEGER,n INTEGER,PRIMARY KEY(a,b)) WITHOUT ROWID;
                """))init.ExecuteNonQuery();
            PreparePaths();
            Array.Clear(Archived);
            using(var cmd=Query("SELECT r,count(*) FROM vertices GROUP BY r"))
            using(var reader=cmd.ExecuteReader())
                while(reader.Read())Archived[reader.GetInt32(0)]=reader.GetInt64(1);
            using(var cmd=Query("SELECT count(*) FROM edges"))ArchivedEdges=(long)cmd.ExecuteScalar()!;
            for(int i=0;i<Nodes.Count;i++)
                Nodes[i].Key=Intern(Nodes[i].Expand(),descriptors[i],out _);
            foreach(var node in Nodes)
                foreach(var (id,count) in node.Next)Record(node,Nodes[id],count,true);
        }

        private static int[] Decode(byte[] bytes)=>RankBinary.Expand(MemoryMarshal.Cast<byte,ulong>(bytes).ToArray());

        private long Intern(int[] x,LiveEquivalence eq,out bool added)
        {
            added=false;
            byte[] bytes=MemoryMarshal.AsBytes(RankBinary.Pack(x).AsSpan()).ToArray();
            using(var cmd=Query("SELECT id,f FROM vertices WHERE s=$p0",eq.Signature))
            using(var reader=cmd.ExecuteReader())
                while(reader.Read()){
                    byte[] prior=(byte[])reader[1];
                    if(bytes.AsSpan().SequenceEqual(prior) || new LiveEquivalence(Decode(prior)).Equivalent(eq))
                        return reader.GetInt64(0);
                }
            int rank=x.Length/Width;
            using var insert=Query("INSERT INTO vertices(r,s,f) VALUES($p0,$p1,$p2) RETURNING id",rank,eq.Signature,bytes);
            long key=(long)insert.ExecuteScalar()!;
            Archived[rank]++;
            added=true;
            return key;
        }

        private bool Record(Node parent,Node child,long count,bool restoring=false)
        {
            using var cmd=Query("INSERT OR IGNORE INTO edges VALUES($p0,$p1,$p2)",parent.Key,child.Key,count);
            if(cmd.ExecuteNonQuery()!=0){ArchivedEdges++;return true;}
            if(!restoring){
                using var update=Query("UPDATE edges SET n=n+1 WHERE a=$p0 AND b=$p1",parent.Key,child.Key);
                update.ExecuteNonQuery();
            }
            return false;
        }

        private int Recall(Random rng)
        {
            if(db==null || Archived.Sum()<=Nodes.Count)return -1;
            byte[] bytes;
            using(var cmd=Query("SELECT f FROM vertices WHERE id>=$p0 AND r BETWEEN 48 AND 54 ORDER BY id LIMIT 1",
                rng.NextInt64(1,Archived.Sum()+1))){
                if(cmd.ExecuteScalar() is not byte[] f)return -1;
                bytes=f;
            }
            Recalled++;
            return Resolve(Decode(bytes),-1,out _);
        }

        // UCB over three excursion depths within each rank and branching stratum.
        private void ChooseDepth(int id,Random rng)
        {
            active=id;
            var n=Nodes[id];
            int start=3*((n.Rank==47?0:n.Rank<=49?2:4)+(n.Next.Count>=3?1:0));
            double total=Trials[start]+Trials[start+1]+Trials[start+2]+2;
            arm=rng.Next(8)==0?start+rng.Next(3):Enumerable.Range(start,3).MaxBy(i=>
                Yield[i]/(1+Trials[i])+Math.Sqrt(2*Math.Log(total)/(1+Trials[i]))+.01*rng.NextDouble());
            Trials[arm]++;
        }

        public int SuggestedDepth(int id)=>id==active?arm%3:1;
    }
}
