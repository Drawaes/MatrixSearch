using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        public long Surveys {get;set;}
        public long ReverseSurveys {get;set;}
        public long Limited {get;set;}
        public long Enumerated {get;set;}
        public long Reductions {get;set;}
        public long StoredPaths {get;set;}
        public long Connections {get;set;}
        public long Meetings {get;set;}
        public int PolicyVersion {get;set;}
        private Task<Neighborhood.Survey>? job;
        private Neighborhood.Survey? readySurvey;
        private int cursor;
        private long origin;
        private long nextSurvey;
        private long resolved;

        private void PreparePaths()
        {
            using var cmd=Query("""
                CREATE TABLE IF NOT EXISTS surveys(id INTEGER PRIMARY KEY,reverse INTEGER,depth INTEGER,layers TEXT,
                    reducible TEXT,drops INTEGER,truncated INTEGER);
                CREATE TABLE IF NOT EXISTS paths(a INTEGER,b INTEGER,reverse INTEGER,steps TEXT,
                    PRIMARY KEY(a,b,reverse)) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS destination ON paths(b,reverse);
                CREATE INDEX IF NOT EXISTS rankindex ON vertices(r);
                CREATE INDEX IF NOT EXISTS arrival ON edges(b);
                CREATE TABLE IF NOT EXISTS bridges(a INTEGER,b INTEGER,PRIMARY KEY(a,b)) WITHOUT ROWID;
                """);
            cmd.ExecuteNonQuery();
            Connections=CountConnections();
            if(PolicyVersion<2){
                foreach(var n in Nodes)n.Reward=0;
                Array.Clear(Trials);
                Array.Clear(Yield);
                PolicyVersion=2;
            }
        }

        // Intersection of directed forward and backward reachable sets.
        // A shared ancestor alone does not give a directed connection.
        private long CountConnections()
        {
            using var collect=Query("""
                WITH RECURSIVE reach(src,dst) AS (
                  SELECT id,id FROM vertices WHERE r=47
                  UNION SELECT src,b FROM edges JOIN reach ON a=dst)
                INSERT OR IGNORE INTO bridges
                SELECT src,dst FROM reach JOIN vertices ON id=dst WHERE r=47 AND src<>dst
                """);
            collect.ExecuteNonQuery();
            using var count=Query("SELECT count(*) FROM bridges");
            return (long)count.ExecuteScalar()!;
        }

        private void ScheduleSurvey()
        {
            // Visit common parents of several low vertices first. Also work
            // backwards by splitting terms of reduced formulas. Only exact,
            // replayed paths enter the intersection index.
            bool reverse=Surveys%4==1 && ReverseSurveys<Nodes.Count(n=>n.Rank==47);
            using var cmd=Query("""
                SELECT v.id,v.f FROM vertices v
                LEFT JOIN edges e ON v.id=e.a LEFT JOIN vertices w ON e.b=w.id
                WHERE v.r BETWEEN $p0 AND $p1 AND NOT EXISTS(SELECT 1 FROM surveys s WHERE s.id=v.id)
                GROUP BY v.id
                ORDER BY count(CASE WHEN w.r=47 THEN 1 END) DESC,
                         count(CASE WHEN w.r=48 THEN 1 END) DESC,v.r,v.id LIMIT 1
                """,reverse?47:48,reverse?47:54);
            using var reader=cmd.ExecuteReader();
            if(!reader.Read()){
                if(reverse)ReverseSurveys=Nodes.Count(n=>n.Rank==47);
                return;
            }
            origin=reader.GetInt64(0);
            int[] start=Decode((byte[])reader[1]);
            job=Task.Run(()=>Neighborhood.Explore(start,reverse,reverse?2:3));
        }

        public void Survey(long round,bool finish,Queue<LiveWalk.Hit> pending)
        {
            if(db==null)return;
            if(job is {} task && (finish || task.IsCompleted)){
                readySurvey=task.GetAwaiter().GetResult();
                job=null;
                cursor=0;
            }
            if(readySurvey is {} visit){
                active=-1;
                int id=Resolve(RankBinary.Expand(visit.Root),-1,out _);
                int limit=finish?visit.Results.Length:Math.Min(cursor+4,visit.Results.Length);
                while(cursor<limit){
                    var path=visit.Results[cursor++];
                    int[] f=RankBinary.Expand(path.Terms);
                    if(Observe(id,f,f.Length<=47*Width))
                        pending.Enqueue(new(2,1,f));
                    long key=resolved;
                    using var cmd=Query("INSERT OR IGNORE INTO paths VALUES($p0,$p1,$p2,$p3)",
                        origin,key,visit.Reverse?1:0,JsonSerializer.Serialize(path.Steps));
                    if(cmd.ExecuteNonQuery()==0)continue;
                    StoredPaths++;
                    using var meet=Query("SELECT a FROM paths WHERE b=$p0 AND reverse=$p1 AND a<>$p2 LIMIT 1",
                        key,visit.Reverse?0:1,origin);
                    if(meet.ExecuteScalar() is long){
                        Meetings++;
                        Nodes[id].Reward+=.5;
                    }
                }
                if(cursor==visit.Results.Length){
                    using var done=Query("INSERT OR IGNORE INTO surveys VALUES($p0,$p1,$p2,$p3,$p4,$p5,$p6)",
                        origin,visit.Reverse?1:0,visit.Depth,JsonSerializer.Serialize(visit.Layers),
                        JsonSerializer.Serialize(visit.Reducible),visit.Drops,visit.Truncated?1:0);
                    done.ExecuteNonQuery();
                    Surveys++;
                    Connections=CountConnections();
                    if(visit.Reverse)ReverseSurveys++;
                    if(visit.Truncated)Limited++;
                    Enumerated+=visit.Layers.Sum();
                    Reductions+=visit.Drops;
                    readySurvey=null;
                    nextSurvey=round+64;
                }
            }
            if(!finish && job==null && readySurvey==null && round>=nextSurvey){
                nextSurvey=round+128;
                ScheduleSurvey();
            }
        }

        private object BridgeSummary()=>new{Surveys,ReverseSurveys,Limited,Enumerated,Reductions,StoredPaths,Meetings,Connections};
    }
}
