using System.Diagnostics;
using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    [LibraryImport("matrix_discovery",EntryPoint="polish_regularized")]
    private static partial int PolishRegularized(double* data,double* stats,int rank,int count,int steps,
        int history,out float ms,double lambda);

    private sealed partial class LiveState
    {
        private static readonly string[] Engines=["walk","defect","polish","orbit","als"];
        private static readonly int[] SharesLive=[36,18,29,5,12];
        private static readonly int[] Caps=[..NormLimits,4096];
        public int? ScheduleRound {get;set;}
        public double[] Device {get;set;}=new double[10];
        public double[] Wall {get;set;}=new double[5];
        public long[] Batches {get;set;}=new long[10];
        public long[] Repairs {get;set;}=new long[3];
        public int[] RepairBest {get;set;}=[4097,4097,4097];
        public long RepairRequests {get;set;}
        public int[][] BinaryParents {get;set;}=[];
        public long Mod4Obstructed {get;set;}
        public int[] LaneAges {get;set;}=new int[10];
        public long[] Restarts {get;set;}=new long[2];
        public long[] ComplexGauges {get;set;}=new long[2];
        public long NormRejects {get;set;}
        public long[] ModularVisits {get;set;}=new long[2];
        public LiveModularOrbit Modular {get;set;}=new();
        public Candidate?[] Leaders {get;set;}=new Candidate?[2*Caps.Length];
        public Candidate[][] Recent {get;set;}=[[],[]];
        public long[] BoundedWins {get;set;}=new long[2];

        private double Spent(int i)=>Device[2*i]+Device[2*i+1];
        private object ScheduleSummary()=>new{
            ScheduleRound, Restarts,ComplexGauges,NormRejects,BoundedWins,Mod4Obstructed,
            engines=Engines.Select((name,i)=>new{
                name,targetPercent=SharesLive[i],kernelMs=Spent(i),wallMs=Wall[i],
                actualPercent=100*Spent(i)/Math.Max(1e-9,Device.Sum()),
                batches=new[]{Batches[i*2],Batches[i*2+1]}
            }),
            sat=Primes.Select((p,i)=>new{p,completed=Repairs[i],bestErrors=RepairBest[i]>4096?(int?)null:RepairBest[i]}),
            leaders=Leaders.Select((c,i)=>new{rank=47-i/Caps.Length,cap=Caps[i%Caps.Length],relative=c==null?(double?)null:Math.Sqrt(c.Loss)/8,
                norm=c==null?(double?)null:NormRatio(c.Factors)})
        };

        private void InitializeSchedule(Candidate[][] population,int round){
            if(ScheduleRound==null){
                ScheduleRound=round;
                Streams.Clear();
                RankBest=[double.MaxValue,double.MaxValue];
                Records=[0,0];
            }
            if(Leaders.Length!=Caps.Length*2){
                var saved=Leaders.OfType<Candidate>().ToArray();
                Leaders=new Candidate?[2*Caps.Length];
                for(int i=0;i<2;i++)Remember(i,saved.Where(c=>c.Rank==47-i));
            }
            for(int slot=0;slot<2;slot++)Remember(slot,population[slot]);
        }

        private void Remember(int slot,IEnumerable<Candidate> fresh){
            foreach(var c in fresh){
                double ratio=NormRatio(c.Factors);
                if(!double.IsFinite(c.Loss)||!(ratio<=4096))continue;
                for(int i=0;i<Caps.Length;i++){
                    int k=Caps.Length*slot+i;
                    if(ratio<=Caps[i] && c.Loss<(Leaders[k]?.Loss??double.MaxValue)){
                        Leaders[k]=c;
                        BoundedWins[slot]++;
                    }
                }
                if(c.Loss<RankBest[slot]){RankBest[slot]=c.Loss;Records[slot]++;}
            }
        }

        // Every kernel competes on the same CUDA event clock. CPU work and
        // checkpoint latency cannot turn a slow host operation into GPU credit.
        private int Engine(int? solved)=>Enumerable.Range(solved==47?1:0,solved==47?4:5)
            .MinBy(i=>Spent(i)/SharesLive[i]);

        public int NextSlot(int? solved){
            if(solved==47)return 1;
            int i=2*Engine(solved);
            return Device[i]*2<=Device[i+1]*3?0:1;
        }

        private Candidate[] Parents(int slot,Candidate[] population)=>
            Leaders.Skip(slot*Caps.Length).Take(Caps.Length).OfType<Candidate>().Concat(Recent[slot])
                .Concat(population.Where(c=>NormRatio(c.Factors)<=4096).Take(4))
                .DistinctBy(c=>Fingerprint(c.Factors)).ToArray();

        public (int[]? Proof,double DeviceMs) Round(int slot,int round,Options settings,Progress h,
            Candidate[] population,List<Candidate> fresh,int? verified){
            int rank=47-slot;
            int seed=unchecked(settings.Seed+round*1640531527)&int.MaxValue;
            int engine=Engine(verified);
            int index=2*engine+slot;
            Visits[slot]++;
            var hit=Collect(slot,round,fresh,false);
            if(hit!=null)return (hit,0);
            Candidate[] parents=engine is 2 or 4 || refine[slot]==null || recovery[slot]==null?
                Parents(slot,population):[];
            Launch(slot,seed,parents,verified==null && slot==0);
            var watch=Stopwatch.StartNew();
            double ms;
            switch(engine){
                case 0:{
                    double before=Walk.KernelMs;
                    var x=Walk.Step(seed,16384,out int p);
                    ms=Walk.KernelMs-before;
                    WalkMs+=watch.Elapsed.TotalMilliseconds;
                    hit=Lift(x,p,48);
                    break;
                }
                case 1:{
                    int p=(Projections[slot]++%3) switch{0=>3,1=>5,_=>101};
                    if(Batches[index]%12==0){
                        int modulus=ModularVisits[slot]++%2==0?5:101;
                        var y=Modular.Step(rank,modulus,seed);
                        if(!FieldResidual(y,modulus).Any(v=>v!=0))hit=Lift(y,modulus,verified??48);
                        else if(HasProducts(y))Defect.Seed(y,modulus);
                    }
                    double before=Defect.KernelMs;
                    var x=Defect.Step(p,rank,seed,8192);
                    ms=Defect.KernelMs-before;
                    DefectMs+=watch.Elapsed.TotalMilliseconds;
                    hit??=Lift(x,p,verified??48);
                    break;
                }
                case 2:
                    ms=Polish(slot,round,seed,parents,fresh);
                    break;
                case 3:{
                    string[] names=["SkewS3","Split","Cycle","Skew","SplitS3"];
                    string label=$"{names[OrbitBatches[slot]++%names.Length]}-{rank}";
                    if(!templates.TryGetValue(label,out var t))templates[label]=t=LiveTemplate.Read(label,rank);
                    double[] parent=OrbitLeaders.GetValueOrDefault(label)??t.Seed;
                    var endpoint=t.Search(NormRatio(parent)<=4096?parent:t.Seed,seed);
                    ms=endpoint.Ms;
                    OrbitMs+=ms;
                    if(NormRatio(endpoint.Best)<=4096){
                        OrbitLeaders[label]=endpoint.Best;
                        fresh.Add(Make(endpoint.Best,round,null,"projected "+label));
                    }else NormRejects++;
                    break;
                }
                default:
                    ms=Generate(slot,round,seed,h,parents,fresh);
                    break;
            }
            if(!double.IsFinite(ms)||ms<0)throw new InvalidDataException("Invalid CUDA timing");
            Device[index]+=ms;
            Batches[index]++;
            Wall[engine]+=watch.Elapsed.TotalMilliseconds;
            if(fresh.Count!=0){
                var best=fresh.MinBy(c=>c.Loss)!;
                if(hit==null && best.Loss<=Near && best.Loss<RankBest[slot] && NormRatio(best.Factors)<=4096){
                    hit=Reconstruct(best.Factors)??Complete(best.Factors)??Escalate(best.Factors,h);
                }
                Remember(slot,fresh);
            }
            return (hit,ms);
        }

        private static void Scatter(Span<double> f,Candidate? basis,Random random,double noise){
            if(basis!=null)basis.Factors.CopyTo(f);
            for(int j=0;j<f.Length;j++)f[j]+=noise*(random.NextDouble()-.5);
        }

        private double Generate(int slot,int round,int seed,Progress h,Candidate[] parents,List<Candidate> fresh){
            const int count=512;
            int rank=47-slot,n=rank*Width;
            var random=new Random(seed);
            Batch batch=Batch.Create(count,rank);
            for(int i=0;i<count;i++){
                var f=batch.Factors.AsSpan(i*n,n);
                Candidate? parent=i%3==0 || parents.Length==0?null:parents[random.Next(parents.Length)];
                while(true){
                    f.Clear();
                    Scatter(f,parent,random,parent==null?.6:i%2==0?.025:.002);
                    ulong key=Fingerprint(f);
                    if(h.Index?.Insert(rank,key)??h.Tested.Add(key)){
                        if(h.Index!=null)h.Archived++;
                        break;
                    }
                    h.ArchiveHits++;
                    parent=null;
                }
                batch.Parents[i]=parent;
                batch.Families[i]=parent==null?1:4;
                batch.Operations[i]="live ALS seed";
            }
            double ms=Solve(batch,rank,96,1e-7);
            h.LastBatch=count;h.Starts+=count;h.Visits++;
            var endpoints=Enumerable.Range(0,count).Where(i=>double.IsFinite(batch.Losses[i]) &&
                NormRatio(batch.Factors.AsSpan(i*n,n))<=4096).OrderBy(i=>batch.Losses[i]).ToArray();
            Recent[slot]=endpoints.Take(4).Concat(endpoints.Where(i=>i%3==0).Take(4)).Distinct()
                .Select(i=>Inspect(batch,i,rank,round)).ToArray();
            fresh.AddRange(Recent[slot]);
            return ms;
        }

        private double Polish(int slot,int round,int seed,Candidate[] parents,List<Candidate> fresh){
            const int count=256;
            int rank=47-slot,n=rank*Width;
            var rng=new Random(seed);
            var data=new double[count*n];
            var stats=new double[count*5];
            var initial=new double[count];
            var perturb=new[]{0.0,.0001,.001,.01,.05};
            for(int i=0;i<count;i++){
                var f=data.AsSpan(i*n,n);
                Candidate? basis=parents.Length==0?null:parents[i%parents.Length];
                double noise=basis==null?.6:i<parents.Length?0:perturb[rng.Next(1,perturb.Length)];
                Scatter(f,basis,rng,noise);
                if(NormRatio(f)>4096 && basis!=null)basis.Factors.CopyTo(f);
                initial[i]=Loss(f);
            }
            double ms=0;
            double last=(Batches[4+slot]%3) switch{0=>1e-6,1=>1e-8,_=>1e-10};
            fixed(double* a=data,b=stats){
                foreach(double lambda in new[]{1e-5,last}){
                    int rc=PolishRegularized(a,b,rank,count,64,1,out float elapsed,lambda);
                    if(rc!=0)throw new InvalidOperationException($"CUDA L-BFGS error {rc}");
                    ms+=elapsed;
                    for(int i=0;i<count;i++){
                        double start=stats[5*i],end=stats[5*i+1];
                        if(!double.IsFinite(start+end)||Math.Abs(start-initial[i])>1e-8*(1+initial[i]))
                            throw new InvalidDataException("L-BFGS initial loss mismatch");
                        initial[i]=end;
                    }
                }
            }
            Polished[slot]+=count;
            PolishMs+=ms;
            HashSet<int> winners=[];
            foreach(int cap in Caps){
                int best=-1;
                for(int i=0;i<count;i++){
                    if(best>=0 && initial[i]>=initial[best])continue;
                    if(NormRatio(data.AsSpan(i*n,n))<=cap)best=i;
                }
                if(best>=0)winners.Add(best);
            }
            foreach(int i in winners){
                Candidate? parent=parents.Length==0?null:parents[i%parents.Length];
                var result=Make(data.AsSpan(i*n,n).ToArray(),round,parent,"regularized GPU L-BFGS");
                if(!double.IsFinite(result.Loss)||Math.Abs(result.Loss-initial[i])>1e-9*(1+initial[i]))
                    throw new InvalidDataException("L-BFGS replay mismatch");
                if(result.Loss<(parent?.Loss??double.MaxValue))Improvements[slot]++;
                fresh.Add(result);
            }
            return ms;
        }
    }
}
