using System.Numerics;

internal static unsafe partial class RankGpu
{
    private static class Neighborhood
    {
        // Indices always address the sorted multiset BEFORE the operation.
        // A split is an inverse merge. A reduction mask gives a linear
        // dependency among outer products on the other two legs.
        internal sealed record Move(int Axis,int I,int J,ulong Mask=0,ushort Split=0);
        internal sealed record Path(ulong[] Terms,Move[] Steps);
        internal sealed record Survey(ulong[] Root,bool Reverse,int Depth,int[] Layers,int[] Reducible,
            long Drops,bool Truncated,Path[] Results);
        private const ulong Leg=65535;
        private const int Limit=20000;
        private static ulong Part(ulong x,int axis)=>(x>>(16*axis))&Leg;
        private static bool Whole(ulong x)=>Part(x,0)!=0 && Part(x,1)!=0 && Part(x,2)!=0;

        internal static ulong[] Apply(ulong[] terms,Move move)
        {
            int i=move.I,j=move.J,a=move.Axis,b=(a+1)%3,c=(a+2)%3;
            var y=(ulong[])terms.Clone();
            if(move.Split!=0){
                ulong mask=(ulong)move.Split<<(16*a);
                Array.Resize(ref y,y.Length+1);
                y[^1]=(y[i]&~(Leg<<(16*a)))|mask;
                y[i]^=mask;
            }else if(move.Mask!=0){
                ulong m=move.Mask;
                if((m&(1UL<<i))==0)throw new InvalidDataException("Missing reduction pivot");
                ulong v=Part(y[i],a)<<(16*a);
                for(;m!=0;m&=m-1)y[BitOperations.TrailingZeroCount(m)]^=v;
                y=Array.FindAll(y,Whole);
            }else{
                if(i==j || Part(y[i],a)!=Part(y[j],a))throw new InvalidDataException("Invalid binary flip");
                y[i]^=Part(y[j],b)<<(16*b);
                y[j]^=Part(y[i],c)<<(16*c);
                if(!Whole(y[i]) || !Whole(y[j]))y=Array.FindAll(y,Whole);
            }
            Array.Sort(y);
            return y;
        }

        private static List<Move>? Reductions(ulong[] x)
        {
            List<Move>? result=null;
            Span<ulong> basis=stackalloc ulong[5*256],line=stackalloc ulong[5];
            for(int a=0;a<3;a++){
                basis.Clear();
                for(int t=0;t<x.Length;t++){
                    ulong u=Part(x[t],(a+1)%3),v=Part(x[t],(a+2)%3);
                    line.Clear();
                    line[4]=1UL<<t;
                    while(u!=0){
                        int k=BitOperations.TrailingZeroCount(u);
                        line[k/4]|=v<<(16*(k%4));
                        u&=u-1;
                    }
                    for(int z=0;z<4;z++){
                        while(line[z]!=0){
                            var row=basis.Slice(5*(64*z+BitOperations.TrailingZeroCount(line[z])),5);
                            if(row[4]==0){line.CopyTo(row);goto Independent;}
                            for(int h=z;h<5;h++)line[h]^=row[h];
                        }
                    }
                    for(ulong m=line[4];m!=0;m&=m-1)
                        (result??=[]).Add(new(a,BitOperations.TrailingZeroCount(m),-1,line[4]));
                    Independent:;
                }
            }
            return result;
        }

        private sealed class Multiset : IEqualityComparer<ulong[]>
        {
            public bool Equals(ulong[]? a,ulong[]? b)=>a.AsSpan().SequenceEqual(b);
            public int GetHashCode(ulong[] x){
                HashCode h=new();
                foreach(ulong t in x)h.Add(t);
                return h.ToHashCode();
            }
        }

        internal static Survey Explore(int[] factors,bool reverse,int depth=3)
        {
            ulong[] root=RankBinary.Pack(factors);
            Array.Sort(root);
            if(root.Length>54 || !root.All(Whole) || FieldResidual(factors,2).Any(v=>v!=0))
                throw new InvalidDataException("Invalid neighbourhood seed");
            int[] layers=new int[depth+1],reducible=new int[depth+1];
            HashSet<ulong[]> seen=new(new Multiset()){root},ends=new(new Multiset());
            Queue<Path> queue=new();
            List<Path> results=[];
            long drops=0;
            bool truncated=false;
            if(reverse){
                // Split along each basis direction on every leg. From the
                // lifted vertex enumerate the reverse direction of flips.
                for(int t=0;t<root.Length;t++)for(int a=0;a<3;a++)for(int h=0;h<16;h++){
                    ushort s=(ushort)(1<<h);
                    if(Part(root[t],a)==s)continue;
                    Move split=new(a,t,-1,Split:s);
                    var x=Apply(root,split);
                    if(!seen.Add(x))continue;
                    queue.Enqueue(new(x,[split]));
                }
            }else queue.Enqueue(new(root,[]));

            while(queue.TryDequeue(out var p)){
                var x=p.Terms;
                int d=p.Steps.Length;
                if(d<=depth)layers[d]++;
                if(!reverse && x.Length>47 && Reductions(x) is {} moves){
                    if(d<=depth)reducible[d]++;
                    foreach(var move in moves){
                        var z=Apply(x,move);
                        drops++;
                        if(ends.Add(z)){
                            Path child=new(z,[..p.Steps,move]);
                            results.Add(child);
                            if(z.Length>47 && seen.Add(z))queue.Enqueue(child);
                        }
                        if(results.Count>=Limit){truncated=true;break;}
                    }
                    if(truncated)break;
                    continue;
                }
                if(reverse)results.Add(p);
                if(d>=depth || x.Length<root.Length)continue;
                for(int i=0;i<x.Length;i++)for(int j=0;j<x.Length;j++)if(i!=j)
                for(int a=0;a<3;a++)if(Part(x[i],a)==Part(x[j],a)){
                    Move op=new(a,i,j);
                    var z=Apply(x,op);
                    // Zero legs remove terms. The reverse search only
                    // uses reversible, fixed-rank flips after a split.
                    if(reverse && z.Length!=x.Length || !seen.Add(z))continue;
                    if(z.Length<x.Length){
                        drops++;
                        if(ends.Add(z))results.Add(new(z,[..p.Steps,op]));
                    }else if(seen.Count<=Limit)queue.Enqueue(new(z,[..p.Steps,op]));
                    else{truncated=true;goto Full;}
                }
                continue;
                Full: break;
            }
            var ordered=results.OrderBy(p=>p.Terms.Length).ThenBy(p=>reverse?-p.Steps.Length:p.Steps.Length)
                .ThenBy(p=>p.Terms[0]^p.Terms[^1]).Take(Math.Max(128,results.Count(p=>p.Terms.Length<=47))).ToArray();
            foreach(var p in ordered)Replay(root,p);
            return new(root,reverse,depth,layers,reducible,drops,truncated,ordered);
        }

        internal static void Replay(ulong[] root,Path path)
        {
            var x=root;
            foreach(var move in path.Steps)x=Apply(x,move);
            if(!x.SequenceEqual(path.Terms) || !x.All(Whole) || FieldResidual(RankBinary.Expand(x),2).Any(v=>v!=0))
                throw new InvalidDataException("Neighbourhood path replay failed");
        }
    }
}
