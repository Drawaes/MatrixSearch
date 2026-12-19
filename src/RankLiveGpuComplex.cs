internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        public long[] GpuFits {get;set;}=new long[2];
        public long[] RealFits {get;set;}=new long[2];
        public double?[] GpuRelative {get;set;}=new double?[2];
        public long[] GpuRejected {get;set;}=new long[2];
        public Stream?[] WideFits {get;set;}=new Stream?[2];

        private const int ComplexCount=188;
        private sealed record StartsBatch(double[] Re,double[] Im,Candidate?[] Donors,double Ridge,
            int[] Seeds,int[] Caps,bool Real,bool Wide);
        private readonly Task<StartsBatch>?[] prepared=new Task<StartsBatch>?[2];

        private Task<StartsBatch> Prepare(int slot,int seed,Candidate[] parents,long visit)
        {
            const int count=ComplexCount;
            int rank=47-slot,n=rank*Width;
            var re=new double[count*n];
            var im=new double[count*n];
            var donors=new Candidate?[count];
            var random=new Random(seed);
            int[] seeds=Enumerable.Range(0,count).Select(i=>visit==0?22400+rank+83*i:random.Next()).ToArray();
            var options=new ParallelOptions{MaxDegreeOfParallelism=6};

            bool real=visit%6==1,wide=visit%8==4,tier=!real && !wide && visit%3==0;
            double ridge=wide?1e-10:real?1e-6:slot==0?6.4e-9:1.56e-8;
            int[] caps=tier?[768]:real?[64,128,256,512]:[768,1024,1536,4096];
            var leaders=Leaders.Skip(slot*Caps.Length).Take(Caps.Length).ToArray();
            var stream=wide?WideFits[slot]??ComplexBest[slot]:ComplexBest[slot];
            return Task.Run(()=>{
                Parallel.For(0,count,options,i=>{
                    var rng=new Random(seeds[i]);
                    int cap=wide?65536:caps[i%caps.Length];
                    bool useStream=!tier && !real && i%3==0 && stream!=null;
                    var parent=useStream?null:leaders[Array.IndexOf(Caps,wide?4096:cap)]
                        ??parents.ElementAtOrDefault(i%Math.Max(1,parents.Length));
                    donors[i]=parent;
                    var source=useStream?stream!.Real:parent?.Factors;
                    if(source==null){
                        source=new double[n];
                        Scatter(source,null,rng,.6);
                    }
                    int variant=tier || i%2==0?4:(i/2)%6;
                    var start=LiveComplexExplore.Start(source,useStream?stream!.Imaginary:null,seeds[i],
                        variant,tier?cap*1.02:cap);
                    start.Real.CopyTo(re,i*n);
                    if(!real)start.Imaginary.CopyTo(im,i*n);
                });
                return new StartsBatch(re,im,donors,ridge,seeds,caps,real,wide);
            });
        }

        private double GpuExplore(int slot,int round,int seed,Candidate[] parents,List<Candidate> fresh,out int[]? hit)
        {
            const int count=ComplexCount,steps=16;
            int rank=47-slot,n=rank*Width;
            long visit=Batches[10+slot];
            var (re,im,donors,ridge,seeds,caps,real,wide)=(prepared[slot]??Prepare(slot,seed,parents,visit)).GetAwaiter().GetResult();
            prepared[slot]=Prepare(slot,seed^0x71aced,parents,visit+1);
            var options=new ParallelOptions{MaxDegreeOfParallelism=8};
            double ms=LiveGpuComplex.Run(re,im,rank,count,steps,ridge);
            GpuFits[slot]+=count;
            if(real)RealFits[slot]+=count;
            hit=null;
            var errors=new double[count];
            Parallel.For(0,count,options,i=>errors[i]=LiveQR.Replay(re.AsSpan(i*n,n),im.AsSpan(i*n,n)));
            int winner=-1;
            Stream? best=null;
            for(int i=0;i<count;i++){
                double error=errors[i];
                if(!double.IsFinite(error)){GpuRejected[slot]++;continue;}
                if(best!=null && error>=best.Relative)continue;
                Stream fit=new(re[(i*n)..((i+1)*n)],im[(i*n)..((i+1)*n)],ridge,error);
                if(!(CombinedNorm(fit)<=(wide?65536:caps[i%caps.Length]))){GpuRejected[slot]++;continue;}
                best=fit;
                winner=i;
            }
            if(best==null)return ms;
            if(wide && best.Relative<(WideFits[slot]?.Relative??double.MaxValue))WideFits[slot]=best;
            if(!(CombinedNorm(best)<=4096))return ms;
            if(best.Relative<(GpuRelative[slot]??double.MaxValue))GpuRelative[slot]=best.Relative;
            var adjusted=LiveComplexExplore.Recover(best.Real,best.Imaginary!,seeds[winner]);
            if(adjusted.Proof!=null){
                if(!Exact(adjusted.Proof))throw new InvalidDataException("Bad GPU gauge proof");
                hit=adjusted.Proof;
            }
            if(!double.IsFinite(adjusted.Relative) || Math.Abs(adjusted.Relative-best.Relative)>1e-8*(1+best.Relative))
                throw new InvalidDataException("Complex gauge replay mismatch");
            Stream result=new(adjusted.Real,adjusted.Imaginary,ridge,adjusted.Relative);
            if(result.Relative<(ComplexBest[slot]?.Relative??double.MaxValue) && CombinedNorm(result)<=4096)
                ComplexBest[slot]=result;
            var c=Make(result.Real,round,donors[winner],"GPU complex projection");
            if(NormRatio(c.Factors)<=4096 && double.IsFinite(c.Loss)){
                fresh.Add(c);
                if(c.Loss<(ExploreParents[slot]?.Loss??double.MaxValue))ExploreParents[slot]=c;
            }
            return ms;
        }
    }
}
