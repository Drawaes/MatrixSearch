using System.Numerics;
using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        private sealed record ExactExit(PairCircuit.Move[] Path,PairCircuit.Route Leave);
        private sealed class Expansion(ExactRoot input,string profile,ulong[] packed)
        {
            public readonly ExactRoot Root=input;
            public readonly string Profile=profile;
            public readonly ulong[] Packed=packed;
            public readonly List<ExactExit> Exits=[];
            public readonly Dictionary<string,ulong[]> Starts=[];
            public readonly bool Isolated=!PairCircuit.Descents(input.Terms).Any();
            public int Pivots,Extended,Triple,Chains,Changed,Longest;
        }

        private static bool LegalPivot(ulong[] x,int axis,ulong mask,int pivot)
        {
            // Every other selected free factor is XORed with the pivot.
            // Equal factors would create zero products, not a rank-48 step.
            for(ulong m=mask^(1UL<<pivot);m!=0;m&=m-1){
                int j=BitOperations.TrailingZeroCount(m);
                if((ushort)((x[j]^x[pivot])>>(16*axis))==0)return false;
            }
            return true;
        }

        private static Expansion Explore(ExactRoot root,ulong[][] masks,int offset)
        {
            ulong[] terms=root.Terms;
            PairCircuit.Check(terms);
            List<ulong> packed=[];
            for(int a=0;a<3;a++){
                foreach(ulong mask in masks[offset+a]){
                    if(mask>>48!=0 || BitOperations.PopCount(mask)<2 || !ExactSupports.One(terms,a,mask))
                        throw new InvalidDataException("Invalid rank-one support");
                    packed.Add(mask|((ulong)a<<48));
                }
            }
            // The high 16 bits of each cached mask name its free leg.
            packed.Sort();
            var r=new Expansion(root,LiveSpan.Profile(terms),packed.ToArray());
            var rng=new Random(unchecked((int)root.Id*1640531527));
            rng.Shuffle(CollectionsMarshal.AsSpan(packed));
            HashSet<(int,string)> reached=[];
            void Reduce(ulong[] x,PairCircuit.Move[] steps)
            {
                foreach(var path in PairCircuit.Descents(x)){
                    string key=Convert.ToBase64String(MemoryMarshal.AsBytes(path.End.AsSpan()));
                    if(!reached.Add((steps.Length,key)))continue;
                    PairCircuit.Check(path.End);
                    r.Exits.Add(new(steps,path));
                }
            }

            // Exhaustively enumerate supports. Pivot and chain exploration
            // use a separate budget. Favor nontrivial short exchanges.
            List<(ulong[] State,PairCircuit.Move Step)> starts=[];
            foreach(ulong word in packed.OrderBy(w=>Priority(w&((1UL<<48)-1)))){
                int a=(int)(word>>48);
                ulong mask=word&((1UL<<48)-1);
                int width=BitOperations.PopCount(mask),taken=0;
                int start=rng.Next(48);
                for(int j=0;j<48 && taken<12 && r.Pivots<96;j++){
                    int i=(start+j)%48;
                    if((mask&(1UL<<i))==0 || !LegalPivot(terms,a,mask,i))continue;
                    var move=new PairCircuit.Move("exchange",a,i,Mask:mask);
                    ulong[] middle=PairCircuit.Apply(terms,move);
                    r.Pivots++;
                    if(width<=46)r.Extended++;
                    if(width==3)r.Triple++;
                    Reduce(middle,[move]);
                    if(++taken==1 && starts.Count<8)starts.Add((middle,move));
                }
            }

            // Grow two independent paths before requesting a reduction.
            // Every extension changes the free leg. Prefer a new pair
            // space, but allow one neutral step to cross a flat region.
            HashSet<string> seen=[r.Profile];
            foreach(var (middle,move) in starts.Take(2)){
                var x=middle;
                List<PairCircuit.Move> path=[move];
                string first=LiveSpan.Profile(x);
                if(seen.Add(first))r.Starts.TryAdd(first,x);
                bool neutral=false;
                int limit=2+rng.Next(3);
                while(path.Count<limit){
                    var step=Extend(x,path[^1].Axis,rng,seen,neutral);
                    if(step==null)break;
                    var (next,op,key)=step.Value;
                    bool fresh=seen.Add(key);
                    neutral|=!fresh;
                    path.Add(op);
                    x=next;
                    if(fresh){
                        r.Changed++;
                        r.Starts.TryAdd(key,x);
                    }
                }
                if(path.Count<2)continue;
                r.Chains++;
                r.Longest=Math.Max(r.Longest,path.Count);
                PairCircuit.Check(x);
                Reduce(x,path.ToArray());
            }
            return r;
        }

        private static int Priority(ulong mask)=>BitOperations.PopCount(mask) switch{
            >=4 and <=46=>0,3=>1,>=47=>2,_=>3
        };

        private static (ulong[] State,PairCircuit.Move Step,string Profile)? Extend(
            ulong[] x,int last,Random rng,HashSet<string> seen,bool requireChange)
        {
            (ulong[],PairCircuit.Move,string)? fallback=null;
            int first=rng.Next(2);
            for(int r=0;r<2;r++){
                int a=(last+1+((first+r)%2))%3;
                var supports=ExactSupports.Find(x,a);
                rng.Shuffle(supports.AsSpan());
                int tested=0;
                foreach(var mask in supports.OrderBy(Priority)){
                    int start=rng.Next(48);
                    for(int j=0;j<48;j++){
                        int i=(start+j)%48;
                        if((mask&(1UL<<i))==0 || !LegalPivot(x,a,mask,i))continue;
                        var move=new PairCircuit.Move("exchange",a,i,Mask:mask);
                        var y=PairCircuit.Apply(x,move);
                        string key=LiveSpan.Profile(y);
                        if(!seen.Contains(key))return (y,move,key);
                        if(!requireChange)fallback??=(y,move,key);
                        tested++;
                        break;
                    }
                    if(tested>=2)break;
                }
            }
            return fallback;
        }
    }
}
