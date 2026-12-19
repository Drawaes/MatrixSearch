using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        private long wideHigh,wideSize,spanKinds;
        private bool wideReady;
        private long exactCount;
        public long WideRoots {get;set;}
        public long SpanStarts {get;set;}
        public long NewSpanProfiles {get;set;}
        public long WalkSpanProfiles {get;set;}
        private void SampleWalkSpan()
        {
            if(Nodes.Count==0)return;
            // Rotate across resident ranks so large excursions cannot crowd
            // out the scarce lower ranks. Sample one representative per root.
            int rank=47+(int)(WideRoots%8);
            int slot=(int)((WideRoots/8*97)%Nodes.Count);
            for(int i=0;i<Nodes.Count;i++){
                var node=Nodes[(slot+i)%Nodes.Count];
                if(node.Key<=0 || node.Rank!=rank)continue;
                if(TrackSpan(LiveSpan.Profile(RankBinary.Pack(node.Expand())),node.Key))WalkSpanProfiles++;
                return;
            }
        }

        private void InitializeWide()
        {
            if(wideReady)return;
            using var create=Query("""
                CREATE TABLE IF NOT EXISTS wide_queue(
                    id INTEGER PRIMARY KEY,depth INTEGER,visits INTEGER DEFAULT 0);
                CREATE INDEX IF NOT EXISTS wide_priority ON wide_queue(visits,depth DESC,id);
                CREATE INDEX IF NOT EXISTS wide_shallow ON wide_queue(visits,id);
                CREATE TABLE IF NOT EXISTS wide_exits(
                    a INTEGER,b INTEGER,axis INTEGER,mask INTEGER,pivot INTEGER,steps TEXT,
                    PRIMARY KEY(a,b)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS span_bank(
                    profile TEXT PRIMARY KEY,vertex INTEGER,uses INTEGER DEFAULT 0,
                    observations INTEGER DEFAULT 1) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS span_novel ON span_bank(uses,observations,profile);
                """);
            create.ExecuteNonQuery();
            // Legacy visits sampled only a subset, so every old vertex
            // starts eligible. Completion is atomic with the mask cache.
            using(var tx=db!.BeginTransaction()){
                if(Scalar("SELECT COUNT(*) FROM pragma_table_info('wide_queue') WHERE name='complete'")==0){
                    using var column=Query("ALTER TABLE wide_queue ADD COLUMN complete INTEGER NOT NULL DEFAULT 0");
                    column.ExecuteNonQuery();
                }
                using var setup=Query("""
                    CREATE INDEX IF NOT EXISTS wide_pending ON wide_queue(depth DESC,id) WHERE complete=0;
                    CREATE TABLE IF NOT EXISTS exact_roots(
                        id INTEGER PRIMARY KEY,supports INTEGER,exits INTEGER,masks BLOB);
                    CREATE TABLE IF NOT EXISTS exact_paths(
                        a INTEGER,b INTEGER,n INTEGER,steps TEXT,PRIMARY KEY(a,b,n)) WITHOUT ROWID;
                    """);
                setup.ExecuteNonQuery();
                tx.Commit();
            }
            exactCount=Scalar("SELECT count(*) FROM exact_roots");
            wideHigh=Scalar("SELECT coalesce(max(id),0) FROM wide_queue");
            wideSize=Scalar("SELECT count(*) FROM wide_queue");
            spanKinds=Scalar("SELECT count(*) FROM span_bank");
            AddToQueue();
            wideReady=true;
        }

        private void AddToQueue()
        {
            // The variable-length split contributes two extra bytes to the
            // three bytes per move. Rank-48 arrivals with no inverse witness
            // remain eligible even before they acquire any outgoing edges.
            using var add=Query("""
                INSERT OR IGNORE INTO wide_queue(id,depth)
                SELECT v.id,coalesce((SELECT (length(steps)-2)/3 FROM witnesses
                    WHERE b=v.id AND reverse=1 LIMIT 1),0)
                FROM vertices v WHERE v.id>$p0 AND v.r=48
                """,wideHigh);
            wideSize+=add.ExecuteNonQuery();
            wideHigh=Scalar("SELECT coalesce(max(id),0) FROM vertices");
        }

        private sealed record ExactRoot(long Id,ulong[] Terms);
        private ExactRoot[] NextWide(int size)
        {
            InitializeWide();
            AddToQueue();
            List<ExactRoot> batch=[];
            // Reserve room for deep reverse paths and for independent
            // arrivals without a split witness, even during a split flood.
            void Read(string condition,int limit)
            {
                if(limit<=0)return;
                using var get=Query($"""
                    SELECT q.id,v.f FROM wide_queue q INDEXED BY wide_pending
                    JOIN vertices v ON q.id=v.id
                    WHERE q.complete=0 AND {condition}
                    ORDER BY q.depth DESC,q.id LIMIT $p0
                    """,limit);
                using var reader=get.ExecuteReader();
                while(reader.Read()){
                    long id=reader.GetInt64(0);
                    if(batch.Any(x=>x.Id==id))continue;
                    var words=MemoryMarshal.Cast<byte,ulong>((byte[])reader[1]).ToArray();
                    Array.Sort(words);
                    batch.Add(new(id,words));
                }
            }
            Read("q.depth>=2",size/2);
            Read("q.depth=0",size/4);
            Read("q.depth=1",size-batch.Count);
            if(batch.Count<size)Read("1",size);
            return batch.ToArray();
        }

        private int SpanStart()
        {
            if(!wideReady || spanKinds==0)return -1;
            using var get=Query("""
                SELECT s.profile,v.f FROM span_bank s JOIN vertices v ON s.vertex=v.id
                ORDER BY s.uses,s.observations,s.profile LIMIT 1
                """);
            using var reader=get.ExecuteReader();
            if(!reader.Read())return -1;
            string key=reader.GetString(0);
            var f=Decode((byte[])reader[1]);
            reader.Close();
            int id=Resolve(f,-1,out _);
            using var update=Query("UPDATE span_bank SET uses=uses+1 WHERE profile=$p0",key);
            update.ExecuteNonQuery();
            SpanStarts++;
            return id;
        }

        private bool TrackSpan(string profile,long id,ulong[]? candidate=null)
        {
            using var seen=Query("UPDATE span_bank SET observations=observations+1 WHERE profile=$p0",profile);
            if(seen.ExecuteNonQuery()>0)return false;
            // An invariant distinguishes spaces but cannot certify equality.
            // Always intern an actual verified representative on first use.
            if(candidate!=null){
                PairCircuit.Check(candidate);
                int[] f=RankBinary.Expand(candidate);
                id=Intern(f,new LiveEquivalence(f),out _);
            }
            using var put=Query("INSERT INTO span_bank(profile,vertex) VALUES($p0,$p1)",profile,id);
            put.ExecuteNonQuery();
            spanKinds++;
            return true;
        }
    }
}
