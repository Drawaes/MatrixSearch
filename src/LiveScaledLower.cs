using System.Numerics;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveScaled
    {
        private readonly record struct Move(int Offset,ulong Terms,int Step);

        // A column is a legal move, represented by its effect on every
        // failed parity. Keep a basis and the actual moves used to form it.
        private sealed class Responses(int count)
        {
            private readonly uint[] pivot=new uint[count],combination=new uint[count];
            private readonly uint[] original=new uint[count];
            private readonly Move[] moves=new Move[count];
            private int size;

            public void Add(uint effect,Move move)
            {
                uint column=effect;
                uint path=1U<<size;
                while(effect!=0){
                    int j=BitOperations.TrailingZeroCount(effect);
                    if(pivot[j]==0){
                        pivot[j]=effect;
                        combination[j]=path;
                        original[size]=column;
                        moves[size++]=move;
                        return;
                    }
                    effect^=pivot[j];
                    path^=combination[j];
                }
            }

            public void Include(Responses other)
            {
                for(int i=0;i<other.size;i++)Add(other.original[i],other.moves[i]);
            }

            public int[]? Solve(int[] x,int mask)
            {
                uint target=(1U<<count)-1,path=0;
                while(target!=0){
                    int j=BitOperations.TrailingZeroCount(target);
                    if(pivot[j]==0)return null;
                    target^=pivot[j];
                    path^=combination[j];
                }
                int[] child=x.ToArray();
                for(;path!=0;path&=path-1){
                    var move=moves[BitOperations.TrailingZeroCount(path)];
                    for(ulong terms=move.Terms;terms!=0;terms&=terms-1){
                        int j=48*BitOperations.TrailingZeroCount(terms)+move.Offset;
                        child[j]=(child[j]+move.Step)&mask;
                    }
                }
                return child;
            }
        }

        // For m=2,4 a mixed-axis update can change the next digit through
        // quadratic terms. Same-axis columns are exactly additive. Mixed
        // proposals are accepted only after replaying the whole tensor.
        internal static int[]? ChangeDigit(Obstruction failure,int q,Random rng,
            IReadOnlyList<Obstruction>? previous=null,int[]? lower=null,bool complete=false,bool requireEarlier=false)
        {
            if(previous!=null)failure=Combine(failure,q,previous);
            int m=failure.Modulus,mask=2*Math.Max(m,q)-1;
            var x=Array.ConvertAll(failure.Data,b=>(int)b);
            int rank=x.Length/48;
            int[]? best=null;
            int cost=int.MaxValue;
            void Consider(int[]? candidate)
            {
                if(candidate==null || !HasProducts(candidate))return;
                if(requireEarlier && SamePrefix(candidate,x,m/2))return;
                if(m>=2*q){
                    for(int j=0;j<candidate.Length;j++)candidate[j]&=m-1;
                    if(!HasProducts(candidate))return;
                }
                int[] residual=Residual(candidate,q,2*m);
                if(!ClearsAll(residual,failure))return;
                int errors=residual.Count(v=>v!=0);
                if(errors<cost){cost=errors;best=candidate;}
            }
            if(lower!=null){
                for(int bit=1;bit<=4;bit<<=1){
                    var child=x.ToArray();
                    for(int j=0;j<x.Length;j++)if((lower[j]&bit)!=0)
                        child[j]=(child[j]+m/2)&mask;
                    Consider(child);
                    if(cost==0)return best;
                }
                if(complete)return best;
            }

            var gradients=failure.Supports.Select(rows=>Contract(x,rows)).ToArray();
            int count=gradients.Length;
            uint[] effects=new uint[x.Length];
            for(int k=0;k<count;k++)for(int j=0;j<x.Length;j++)
                if((gradients[k][j]&2)!=0)effects[j]|=1U<<k;

            var mixed=new Responses(count);
            Responses[] axes=[new(count),new(count),new(count)];
            Span<ulong> pivot=stackalloc ulong[64];
            int first=rng.Next(3);
            for(int pass=0;pass<3;pass++){
                int axis=(first+pass)%3,a=16*axis,b=16*((axis+1)%3),c=16*((axis+2)%3);
                var axisMoves=axes[axis];
                pivot.Clear();
                // Nullspace of the 256 by rank matrix of outer products.
                // The same basis works for all 16 fibres of this axis.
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
                        uint effect=0;
                        for(ulong u=d;u!=0;u&=u-1)effect^=effects[48*BitOperations.TrailingZeroCount(u)+a+i];
                        if(effect==0)continue;
                        var move=new Move(a+i,d,rng.Next(2)==0?m/2:-m/2);
                        axisMoves.Add(effect,move);
                        mixed.Add(effect,move);
                    }
                }
                Consider(axisMoves.Solve(x,mask));
                if(cost==0)return best;
            }
            Consider(mixed.Solve(x,mask));
            if(best!=null)return best;

            // Preserve the older digits whenever possible. Only relax one
            // when the other legs absorb its entire power of two.
            // If the full mod-four projection is inconsistent, put those
            // earlier moves first so that an infeasible pivot cannot mask one.
            Responses[]? recent=null;
            Responses? recentMixed=null;
            if(requireEarlier){
                recent=axes;
                recentMixed=mixed;
                axes=[new(count),new(count),new(count)];
                mixed=new(count);
            }
            for(int pass=0;pass<3;pass++){
                int axis=(first+pass)%3,a=16*axis,b=16*((axis+1)%3),c=16*((axis+2)%3);
                var axisMoves=axes[axis];
                for(int t=0;t<rank;t++){
                    int u=0,v=0;
                    for(int i=0;i<16;i++){u|=x[48*t+b+i];v|=x[48*t+c+i];}
                    int divisor=Math.Min(m,(u*v)&-(u*v));
                    if(divisor<4)continue;
                    for(int i=0;i<16;i++){
                        uint effect=0;
                        for(int k=0;k<count;k++)
                            if((gradients[k][48*t+a+i]&divisor)!=0)effect|=1U<<k;
                        if(effect==0)continue;
                        var move=new Move(a+i,1UL<<t,m/divisor);
                        axisMoves.Add(effect,move);
                        mixed.Add(effect,move);
                    }
                }
                if(recent!=null)axisMoves.Include(recent[axis]);
                Consider(axisMoves.Solve(x,mask));
                if(cost==0)return best;
            }
            if(recentMixed!=null)mixed.Include(recentMixed);
            Consider(mixed.Solve(x,mask));
            return best;
        }

        private static bool SamePrefix(int[] x,int[] y,int modulus)
        {
            for(int i=0;i<x.Length;i++)if(((x[i]^y[i])&(modulus-1))!=0)return false;
            return true;
        }

        // Redistributing a factor can make old left-null vectors visible
        // to the current digit. Solve their parities simultaneously again.
        private static int[]? GaugeCorrection(int[] x,Obstruction failure,int q)
        {
            var g=failure.Supports.Select(w=>Contract(x,w)).ToArray();
            var system=new Responses(g.Length);
            for(int j=0;j<x.Length;j++){
                uint effect=0;
                for(int k=0;k<g.Length;k++)if((g[k][j]&1)!=0)effect|=1U<<k;
                if(effect!=0)system.Add(effect,new(j%48,1UL<<(j/48),failure.Modulus));
            }
            var y=system.Solve(x,2*q-1);
            return y!=null && HasProducts(y) && Clears(y,q,failure)?y:null;
        }
    }
}
