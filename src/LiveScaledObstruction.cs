using System.Numerics;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveScaled
    {
        // Rows is the support of a binary left-null vector w. Data contains
        // the specific factors at the failed digit, not a hash of the parent.
        public sealed record Obstruction(int Modulus,byte[] Data,int[] Rows);

        private static int[] Contract(int[] x,int[] rows)
        {
            var g=new int[x.Length];
            foreach(int h in rows){
                for(int t=0;t<x.Length;t+=48){
                    int a=t+h/256,b=t+16+h/16%16,c=t+32+h%16;
                    g[a]+=x[b]*x[c];
                    g[b]+=x[a]*x[c];
                    g[c]+=x[a]*x[b];
                }
            }
            return g;
        }

        // Replay against the original equations independently of elimination.
        // J^T w = 0 and w^T (qT - F)/m = 1 certify impossibility only for
        // increments divisible by m at this particular point.
        internal static bool VerifyObstruction(Obstruction failure,int q)
        {
            int m=failure.Modulus;
            if(m<2 || m>=MaxModulus || !BitOperations.IsPow2(m) ||
                failure.Data.Length is 0 or >3072 || failure.Data.Length%48!=0 ||
                failure.Rows.Length is 0 or >4096)return false;
            int last=-1;
            foreach(int h in failure.Rows){
                if(h<=last || h>=4096)return false;
                last=h;
            }
            var x=Array.ConvertAll(failure.Data,b=>(int)b);
            if(!HasProducts(x) || x.Any(v=>v>=2*Math.Max(q,m)))return false;
            var r=Residual(x,q,2*m);
            if(r.Any(v=>(v&(m-1))!=0))return false;
            int right=0;
            foreach(int h in failure.Rows)right^=r[h];
            return right==m && Contract(x,failure.Rows).All(v=>(v&1)==0);
        }

        private static bool Clears(int[] x,int q,Obstruction failure)
        {
            int m=failure.Modulus;
            var r=Residual(x,q,2*m);
            if(r.Any(v=>(v&(m-1))!=0))return false;
            int right=0;
            foreach(int h in failure.Rows)right^=r[h];
            return right==0;
        }

        // Change the preceding digit on one axis. With the other two axes
        // fixed the tensor is exactly linear, even at m=2. Seek d with
        // J d = 0 (mod 2) and (w^T J / 2) d = 1 (mod 2). Then (m/2)d
        // preserves all equations modulo m and reverses the failed parity.
        internal static int[]? ChangeDigit(Obstruction failure,int q,Random rng,IReadOnlyList<Obstruction>? previous=null)
        {
            int m=failure.Modulus,mask=2*Math.Max(m,q)-1;
            int[] x=Array.ConvertAll(failure.Data,b=>(int)b);
            int rank=x.Length/48;
            int[] g=Contract(x,failure.Rows);
            int[]? best=null;
            int bestCost=int.MaxValue,attempts=0;
            // Several lower-digit choices can remove the same contradiction.
            // Prefer fewer failed equations and, on ties, fewer recurring
            // parities. Older witnesses are hints only at a different point.
            bool Consider(int[] child)
            {
                if(!HasProducts(child))return false;
                int[] r=Residual(child,q,2*m);
                int cost=0,parity=0;
                foreach(int v in r){
                    if((v&(m-1))!=0)throw new InvalidDataException("Lower digit changed");
                    if(v!=0)cost+=8;
                }
                foreach(int h in failure.Rows)parity^=r[h];
                if(parity!=0)throw new InvalidDataException("Failed lower-digit witness replay");
                if(previous!=null)foreach(var old in previous){
                    if(old.Modulus!=m || old.Data.Length!=x.Length)continue;
                    int p=0;
                    foreach(int h in old.Rows)p^=r[h];
                    if(p!=0)cost++;
                }
                if(cost<bestCost){best=child;bestCost=cost;}
                return cost==0 || ++attempts>=6;
            }
            Span<ulong> pivot=stackalloc ulong[64],test=stackalloc ulong[16];
            int initial=rng.Next(3);
            for(int pass=0;pass<3;pass++){
                int axis=(initial+pass)%3;
                test.Clear();
                for(int t=0;t<rank;t++)
                    for(int i=0;i<16;i++)
                        if((g[48*t+16*axis+i]&2)!=0)test[i]|=1UL<<t;
                if(!test.ContainsAnyExcept(0UL))continue;

                pivot.Clear();
                int b=16*((axis+1)%3),c=16*((axis+2)%3);
                for(int j=0;j<16;j++)for(int k=0;k<16;k++){
                    ulong row=0;
                    for(int t=0;t<rank;t++)
                        if((x[48*t+b+j]&x[48*t+c+k]&1)!=0)row|=1UL<<t;
                    while(row!=0){
                        int col=BitOperations.TrailingZeroCount(row);
                        if(pivot[col]==0){pivot[col]=row;break;}
                        row^=pivot[col];
                    }
                }
                int start=rng.Next(rank);
                for(int trial=0;trial<rank;trial++){
                    int free=(start+trial)%rank;
                    if(pivot[free]!=0)continue;
                    ulong d=1UL<<free;
                    for(int col=free-1;col>=0;col--)
                        if((BitOperations.PopCount(d&pivot[col])&1)!=0)d|=1UL<<col;
                    for(int i=0;i<16;i++){
                        if((BitOperations.PopCount(d&test[i])&1)==0)continue;
                        var child=x.ToArray();
                        for(ulong terms=d;terms!=0;terms&=terms-1){
                            int j=48*BitOperations.TrailingZeroCount(terms)+16*axis+i;
                            child[j]=(child[j]+(rng.Next(2)==0?m/2:-m/2))&mask;
                        }
                        if(Consider(child))return best;
                    }
                }
            }
            // For an even derivative whose valuation exceeds one, a still
            // earlier digit can be free. Try that digit without crossing axes.
            for(int col=0;col<x.Length;col++){
                int common=g[col]&-g[col];
                if(common<4 || common>m)continue;
                int t=col/48*48,axis=col/16%3;
                int b=t+16*((axis+1)%3),c=t+16*((axis+2)%3);
                int u=0,v=0;
                for(int i=0;i<16;i++){u|=x[b+i];v|=x[c+i];}
                if(((u*v)&(common-1))!=0)continue;
                var child=x.ToArray();
                child[col]=(child[col]+m/common)&mask;
                if(Consider(child))return best;
            }
            return best;
        }

        // Work on copies of the same parent so each axis can compete.
        // Only accept a step that preserves the witness correction and
        // strictly improves the full modular precision profile.
        private static int[] Refine(int[] x,Obstruction failure,int q,Random rng)
        {
            int m=failure.Modulus;
            if(m>=2*q)return x;
            int anchor=failure.Rows[rng.Next(failure.Rows.Length)];
            int first=rng.Next(3);
            var best=x;
            if(Inspect(x,q,out _,out _,out long score)==0)return x;
            for(int k=0;k<3;k++){
                var next=RepairDigit(x,q,(first+k)%3,rng,anchor);
                if(next==null)continue;
                Inspect(next,q,out _,out _,out long merit);
                if(merit>=score || !Clears(next,q,failure))continue;
                score=merit;
                best=next;
                if(score==0)break;
            }
            return best;
        }

        // Revisit a saved obstruction from its own parent. Prefer a digit
        // change, then a different factor gauge, and solve fibres starting
        // at one of the original contradictory equations.
        private static int[]? GuidedTemplate(Obstruction failure,int q,Random rng,Lane lane)
        {
            if(!VerifyObstruction(failure,q))throw new InvalidDataException("Invalid scaled obstruction");
            lane.Guided++;
            int m=failure.Modulus;
            var selected=ChangeDigit(failure,q,rng,lane.Failed);
            var x=selected??Array.ConvertAll(failure.Data,b=>(int)b);
            if(selected==null){
                var row=Array.ConvertAll(x,v=>(sbyte)(((v+q)&(2*q-1))-q));
                lane.Redistributed+=Redistribute(row,q,rng);
                x=Array.ConvertAll(row,v=>v&(2*q-1));
                var g=Contract(x,failure.Rows);
                int j=Array.FindIndex(g,v=>(v&1)!=0);
                if(j>=0){
                    x[j]^=m;
                    if(!HasProducts(x))x[j]^=m;
                }
            }
            x=Refine(x,failure,q,rng);
            if(!Clears(x,q,failure))return null;
            lane.GuidedRepairs++;
            for(int j=0;j<x.Length;j++)x[j]=((x[j]+q)&(2*q-1))-q;
            if(Inspect(x,q,out _,out _)==0)Enqueue(lane,x,2*q,q);
            return x;
        }
    }
}
