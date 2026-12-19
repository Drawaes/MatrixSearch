using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    [LibraryImport("matrix_scaled",EntryPoint="scaled_repair")]
    private static partial int ScaledRepair(sbyte* data,int* result,int rank,int count,int q,int sweeps,int seed,out float ms);

    // Work with integral factors of q*T. Never pass a zero-target identity
    // to the ordinary binary quotient or unscaled Hensel lifter.
    private sealed class LiveScaled
    {
        public sealed class Lane
        {
            public long Trials {get;set;}
            public int Best {get;set;}=4097;
            public long Improvements {get;set;}
            public long Liftable {get;set;}
            public long Digits {get;set;}
            public long Deletions {get;set;}
            public int DeletionBest {get;set;}=4097;
            public int[]? Parent {get;set;}
        }
        public Lane[] Lanes {get;set;}=Enumerable.Range(0,6).Select(_=>new Lane()).ToArray();
        public object Summary()=>Lanes.Select((l,i)=>new{rank=47-i/3,q=2<<(i%3),l.Trials,l.Best,l.Deletions,l.DeletionBest,l.Improvements,l.Liftable,l.Digits});

        // Each pair or triple cancels over Z. Mix the three directions,
        // sharing one fibre of T and drawing from its four entries.
        internal static void Start(Span<sbyte> data,int rank,Random rng)
        {
            data.Clear();
            for(int t=0;t<rank;){
                int count=rank-t==3?3:2;
                int axis=rng.Next(3),a=rng.Next(4),b=rng.Next(4),c=rng.Next(4);
                int other=(c+rng.Next(1,4))%4;
                int u=48*t+16*axis,v=48*t+16*((axis+1)%3),w=48*t+16*((axis+2)%3);
                data[u+4*a+b]=1;
                data[v+4*b+c]=1;
                data[w+4*c+a]=1;
                if(rng.Next(3)==0)data[v+4*b+other]=(sbyte)(rng.Next(2)*2-1);
                if(rng.Next(3)==0)data[w+4*other+a]=(sbyte)(rng.Next(2)*2-1);
                if(rng.Next(3)==0)data[u+4*((a+1)%4)+b]=1;
                for(int j=1;j<count;j++)data.Slice(t*48,48).CopyTo(data.Slice((t+j)*48));
                if(count==3){
                    data.Slice(u+48,16).Clear();
                    data[u+48+4*a+(b+1)%4]=1;
                    data[u+96+4*a+(b+1)%4]=1;
                }
                for(int k=0;k<16;k++)data[u+48*(count-1)+k]*=-1;
                t+=count;
            }
        }

        internal static int[] Residual(int[] x,int q,int m)
        {
            var r=FieldResidual(x,m);
            for(int i=0;i<4;i++)for(int j=0;j<4;j++)for(int k=0;k<4;k++){
                int h=(4*i+j)*256+(4*j+k)*16+4*k+i;
                r[h]=Mod(r[h]+q-1,m);
            }
            return r;
        }

        internal static int[]? Extend(int[] seed,int q,Lane lane)
        {
            int m=q*2;
            int[] x=Array.ConvertAll(seed,v=>Mod(v,m));
            if(!HasProducts(x) || Residual(x,q,m).Any(v=>v!=0))return null;
            lane.Liftable++;
            while(m<=128){
                var y=Array.ConvertAll(x,t=>t>m/2?t-m:t);
                if(Residual(y,q,1<<24).All(v=>v==0)){
                    for(int i=0;i<y.Length;i++)y[i]*=i%48>=32?Scale/q:Scale;
                    if(Exact(y))return y;
                }
                var residual=Residual(x,q,2*m);
                var d=LiftCorrections(x,2,m,supplied:residual,directions:0);
                if(d==null)return null;
                for(int j=0;j<x.Length;j++)x[j]+=m*d[0][j];
                m*=2;
                if(Residual(x,q,m).Any(v=>v!=0))throw new InvalidDataException("Scaled digit replay failed");
                lane.Digits++;
            }
            return null;
        }

        private sealed record LiftSeed(sbyte[] X,int[] Even);
        private readonly List<LiftSeed>[] bank=[[],[],[]];
        private int sourceCursor;

        // Normalize the three legs separately in Z/(2q). Scale has
        // valuation four. A term can have an even weight even when
        // none of the factors is integral in its original gauge.
        private static LiftSeed? Normalize(int[] raw,int q)
        {
            int m=2*q,odd=Scale/16,inv=1;
            while((odd*inv)%m!=1)inv+=2;
            int[] y=new int[raw.Length];
            List<int> even=[];
            for(int t=0;t<raw.Length;t+=48){
                int power=System.Numerics.BitOperations.Log2((uint)q)-12;
                for(int j=t;j<t+48;j+=16){
                    int v=32;
                    for(int k=j;k<j+16;k++)v=Math.Min(v,System.Numerics.BitOperations.TrailingZeroCount((uint)raw[k]));
                    if(v==32)return null;
                    for(int k=j;k<j+16;k++)y[k]=Mod((long)(raw[k]>>v)*inv,m);
                    power+=v;
                }
                if(power<0 || (1<<Math.Min(power,16))>=m)return null;
                if(power>0)even.Add(t/48);
                for(int j=t+32;j<t+48;j++)y[j]=Mod(y[j]<<power,m);
            }
            if(even.Count<2 || even.Count==48)return null;
            if(Residual(y,q,m).Any(v=>v!=0))throw new InvalidDataException("Scaled family normalization");
            return new(Array.ConvertAll(y,v=>(sbyte)(v>=q?v-m:v)),even.ToArray());
        }

        private void AddFamily()
        {
            if(sourceCursor>=LaurentParameters.Length+1)return;
            var (a,b)=sourceCursor==0?(1,1):LaurentParameters[sourceCursor-1];
            sourceCursor++;
            var point=LaurentPoint(a,b);
            for(int i=0;i<3;i++)if(Normalize(point,2<<i) is {} s)bank[i].Add(s);
        }

        private static void Delete(Span<sbyte> f,int rank,LiftSeed s,Random rng)
        {
            int a=rng.Next(s.Even.Length);
            int first=s.Even[a],second=rank==47?-1:s.Even[(a+rng.Next(1,s.Even.Length))%s.Even.Length];
            int dst=0;
            for(int t=0;t<48;t++){
                if(t==first || t==second)continue;
                s.X.AsSpan(t*48,48).CopyTo(f[dst..]);
                dst+=48;
            }
            // Randomize a high digit of several legs. The zero sum over
            // the binary field remains intact after deleting even terms.
            for(int j=rng.Next(8);j>0;j--){
                int h=rng.Next(f.Length);
                if(h%48<32)f[h]^=2;
            }
        }

        public (double Ms,int[]? Proof,double Reward) Step(int slot,long visit,int seed,int count=1024)
        {
            int idx=(int)(visit%3),q=2<<idx,rank=47-slot,n=rank*48;
            Lane lane=Lanes[slot*3+idx];
            var data=new sbyte[count*n];
            var scores=new int[count];
            var rng=new Random(seed);
            AddFamily();
            int cuts=bank[idx].Count==0?0:count/2;
            lane.Deletions+=cuts;
            for(int i=0;i<count;i++){
                var f=data.AsSpan(i*n,n);
                if(i<cuts)Delete(f,rank,bank[idx][rng.Next(bank[idx].Count)],rng);
                else if(i%3!=0 || lane.Parent==null)Start(f,rank,rng);
                else{
                    for(int j=0;j<n;j++)f[j]=(sbyte)lane.Parent[j];
                    // Resample one or more entire cancelling blocks. The
                    // binary zero relation survives all even corrections.
                    for(int k=0;k<=i%6;k++){
                        int t=2*rng.Next(rank/2),r=rank-t==3?3:2;
                        Start(f.Slice(t*48,r*48),r,rng);
                    }
                }
            }
            float ms;
            fixed(sbyte* x=data)fixed(int* s=scores){
                int rc=ScaledRepair(x,s,rank,count,q,3,seed,out ms);
                if(rc!=0)throw new InvalidOperationException($"Scaled CUDA error {rc}");
            }
            lane.Trials+=count;
            int best=cuts,cut=0;
            for(int i=0;i<cuts;i++)if(scores[i]<scores[cut])cut=i;
            for(int i=cuts;i<count;i++)if(scores[i]<scores[best])best=i;
            double reward=0;
            for(int i=0;i<count;i++){
                if(i!=best && (cuts==0 || i!=cut) && scores[i]!=0)continue;
                var values=Array.ConvertAll(data.AsSpan(i*n,n).ToArray(),v=>(int)v);
                if(Residual(values,q,q*2).Count(v=>v!=0)!=scores[i] ||
                    Residual(values,q,2).Any(v=>v!=0))throw new InvalidDataException("Scaled CUDA replay mismatch");
                if(!HasProducts(values)){
                    if(scores[i]!=0)continue;
                    values=values.Chunk(48).Where(HasProducts).SelectMany(t=>t).ToArray();
                    if(values.Length==0)throw new InvalidDataException("Empty scaled sum");
                }
                if(i<cuts){
                    if(scores[i]<lane.DeletionBest && lane.DeletionBest<4097)reward+=.1;
                    lane.DeletionBest=Math.Min(lane.DeletionBest,scores[i]);
                }
                else if(scores[i]<lane.Best){
                    if(lane.Best!=4097){lane.Improvements++;reward+=.25;}
                    lane.Best=scores[i];
                    lane.Parent=values;
                }
                if(scores[i]==0 && Extend(values,q,lane) is {} exact)return (ms,exact,reward);
            }
            return (ms,null,reward);
        }
    }
}
