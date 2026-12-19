using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    // Mutable solver state is copied only when the checkpoint writer accepts a snapshot.
    // Tasks and QR workspaces belong to the running process, never to its snapshot.
    private sealed class LiveState
    {
        public sealed record Stream(double[] Real,double[]? Imaginary,double Ridge,double Relative);
        public LiveDefect Defect {get;set;}=new();
        public LiveWalk Walk {get;set;}=new();
        public Dictionary<string,Stream> Streams {get;set;}=[];
        public int FirstRound {get;set;}
        public bool Seeded {get;set;}
        public long[] Visits {get;set;}=new long[2];
        public double[] Elapsed {get;set;}=new double[2];
        public long[] Polished {get;set;}=new long[2];
        public long[] Improvements {get;set;}=new long[2];
        public long[] Iterations {get;set;}=new long[2];
        public long[] Starts {get;set;}=new long[2];
        public long[] ScheduleTrials {get;set;}=new long[2];
        public long[] ScheduleGains {get;set;}=new long[2];
        public long[] GaugeTrials {get;set;}=new long[2];
        public long[] Projections {get;set;}=new long[2];
        public double PolishMs {get;set;}
        public double WalkMs {get;set;}
        public double DefectMs {get;set;}
        public long Lifts {get;set;}
        public long ModularHits {get;set;}
        public long SatRuns {get;set;}
        public long SatGains {get;set;}
        public long SatFailures {get;set;}
        public int? SatBest {get;set;}
        public int NumericalFailures {get;set;}
        public string? LastFailure {get;set;}
        public double[] RankBest {get;set;}=[double.MaxValue,double.MaxValue];
        public long[] Records {get;set;}=new long[2];
        public long Imported {get;set;}
        public bool CatalogSeeded {get;set;}
        public long CatalogImports {get;set;}
        public long[] OrbitBatches {get;set;}=new long[2];
        public double OrbitMs {get;set;}
        public Dictionary<string,double[]> OrbitLeaders {get;set;}=[];
        private readonly Dictionary<string,LiveTemplate> templates=[];
        public string[] Attempted {get;set;}=[];
        private readonly Dictionary<string,LiveQR.Session>[] sessions=[new(),new()];
        private readonly Task<RefinementResult>?[] refine=new Task<RefinementResult>?[2];
        private readonly Task<Recovery>?[] recovery=new Task<Recovery>?[2];
        private Task<SatResult>? sat;
        private string directory="";
        private const string SatExe="tools/LiveSat/bin/Release/net10.0/win-x64/LiveSat.exe";
        private const string AuditRoot="results/discovery-audit";
        private const int Steps=768;
        private sealed record RefinementResult(string Key,Stream Value,Candidate? Parent);
        private sealed record Recovery(double[] Refined,Candidate Parent,int[]? Exact);
        private sealed record SatResult(int[] Values,int Original,int Errors);

        public LiveState Freeze()=>JsonSerializer.Deserialize<LiveState>(JsonSerializer.SerializeToUtf8Bytes(this))!;
        public object Summary()=>new{
            FirstRound,Imported,rankOrder=new[]{47,46},Visits,Elapsed,Polished,Improvements,PolishMs,
            Iterations,Starts,ScheduleTrials,ScheduleGains,GaugeTrials,Projections,WalkMs,DefectMs,Lifts,ModularHits,
            SatRuns,SatGains,SatFailures,SatBest,NumericalFailures,LastFailure,Records,OrbitBatches,OrbitMs,CatalogImports,
            orbitRelative=OrbitLeaders.ToDictionary(k=>k.Key,k=>Math.Sqrt(Loss(k.Value))/8),
            bestRelative=RankBest.Select(x=>x==double.MaxValue?(double?)null:Math.Sqrt(x)/8),
            streams=Streams.ToDictionary(x=>x.Key,x=>new{x.Value.Relative,x.Value.Ridge}),
            defects=Defect.Summary(),walk=Walk.Summary()
        };
        public int NextSlot(int? solved)=>solved==47?1:Elapsed[0]*2<=Elapsed[1]*3?0:1;

        public void Initialize(Candidate[][] population,int round,string path){
            directory=path;
            if(!File.Exists(SatExe))throw new FileNotFoundException("Build tools/LiveSat in Release first",SatExe);
            if(!CatalogSeeded){
                foreach(string filename in Directory.EnumerateFiles(AuditRoot+"/ModularCatalog","*.json").Order(StringComparer.Ordinal)){
                    using var doc=JsonDocument.Parse(File.ReadAllBytes(filename));
                    var e=doc.RootElement;
                    if(e.ValueKind!=JsonValueKind.Object || !e.TryGetProperty("Blocks",out var blocks) ||
                        !e.TryGetProperty("P",out var prime) || prime.GetInt32() is not (5 or 101) ||
                        e.GetProperty("Rank").GetInt32() is not (46 or 47) || e.GetProperty("Fifth").GetBoolean()) continue;
                    int p=prime.GetInt32();
                    int[] x=blocks.EnumerateArray().SelectMany(b=>b.GetProperty("Factors").Deserialize<int[]>()!
                        .Select((v,i)=>i%48<16?v*b.GetProperty("Weight").GetInt32()%p:v)).ToArray();
                    if(!HasProducts(x))continue;
                    if(FieldResidual(x,p).Count(v=>v!=0)!=e.GetProperty("Errors").GetInt32())throw new InvalidDataException(filename);
                    Defect.Seed(x,p);CatalogImports++;
                }
                CatalogSeeded=true;
            }
            if(Seeded)return;
            FirstRound=round;
            foreach(int rank in new[]{47,46}){
                int slot=47-rank;
                var current=population[slot];
                var imported=new List<Candidate>();
                foreach(int group in new[]{2,3}){
                    string input=$"{AuditRoot}/Gpu/long-cross/best-{rank}-1-{group}.json";
                    using var j=JsonDocument.Parse(File.ReadAllBytes(input));
                    double[] f=j.RootElement.GetProperty("factors").Deserialize<double[]>()!;
                    if(f.Length!=48*rank||!double.IsFinite(Loss(f))||Math.Abs(Loss(f)-j.RootElement.GetProperty("loss").GetDouble())>1e-9)
                        throw new InvalidDataException(input);
                    imported.Add(Make(f,round,null,group==2?"real QR seed":"complex QR real part"));
                    using var q=JsonDocument.Parse(File.ReadAllBytes($"{AuditRoot}/LongQR/elite-{rank}-qr-{(group==2?"R":"C")}.json"));
                    var e=q.RootElement;
                    double[] qr=e.GetProperty("real").Deserialize<double[]>()!;
                    double[]? im=group==2?null:e.GetProperty("imaginary").Deserialize<double[]>();
                    Streams[Key(rank,group-2)]=new(qr,im,0,e.GetProperty("final").GetDouble());
                }
                population[slot]=SelectPopulation(current.Concat(imported));
                RankBest[slot]=population[slot][0].Loss;Imported+=imported.Count;
                foreach(int p in new[]{3,5,101}){
                    foreach(string tag in new[]{"confirm","extra-9422","extra-9423"})
                    foreach(bool projection in new[]{true,false}){
                        using var json=JsonDocument.Parse(File.ReadAllBytes($"{AuditRoot}/Gpu/{tag}/search-{p}-{rank}-{projection}.json"));
                        var parents=json.RootElement.GetProperty("parents").Deserialize<int[][]>()!;
                        var final=json.RootElement.GetProperty("final").Deserialize<int[]>()!;
                        foreach(int i in Enumerable.Range(0,parents.Length).OrderBy(j=>final[j]/32).Take(2).Append(0).Distinct()){
                            if(!HasProducts(parents[i]))continue;
                            Defect.Seed(parents[i],p);
                        }
                    }
                    foreach(var row in File.ReadLines("src/RankCutStarts.txt").Take(4)){
                        int[] f=row.Take(rank*48).Select(c=>c=='2'?p-1:c-'0').ToArray();
                        Defect.Seed(f,p);
                    }
                }
            }
            Defect.Seed(File.ReadAllText("tools/Discovery/Sat/F3Two.txt").Trim().Select(c=>c-'0').ToArray(),3);
            Seeded=true;
        }
        private static Candidate Make(double[] f,int round,Candidate? parent,string name)=>
            Link(new(f.Length/48,round,-1,0,0,"jacobian",Loss(f),f),parent,name);
        private static string Key(int rank,int lane)=>$"{rank}-{lane}";
        private void Failure(Exception e){
            LastFailure=e.GetBaseException().Message;
            Console.Error.WriteLine($"Live search: {LastFailure}");
        }
        private static int Errors(int[] x)=>FieldResidual(x,3).Count(t=>t!=0);
        private SatResult Repair(int[] original,int seed){
            string input=Path.Combine(directory,"sat-in.json"),output=Path.Combine(directory,"sat-out.json");
            Program.Save(input,original);
            if(File.Exists(output))File.Delete(output);
            ProcessStartInfo info=new(Path.GetFullPath(SatExe)){CreateNoWindow=true,UseShellExecute=false};
            foreach(string arg in new[]{input,output,seed.ToString(),"2200"})info.ArgumentList.Add(arg);
            using var proc=Process.Start(info)??throw new IOException("SAT did not start");
            if(!proc.WaitForExit(30000)){
                proc.Kill(true);proc.WaitForExit();throw new TimeoutException("SAT exceeded 30 seconds");
            }
            if(proc.ExitCode!=0)throw new IOException($"SAT exit {proc.ExitCode}");
            var x=JsonSerializer.Deserialize<int[]>(File.ReadAllBytes(output))!;
            if(x.Length!=2256 || x.Any(v=>(uint)v>2))throw new InvalidDataException("Invalid SAT output");
            return new(x,Errors(original),Errors(x));
        }
        private int[]? Lift(int[]? x,int p,int ceiling){
            if(x==null || x.Length>=ceiling*48)return null;
            if(p==0)return Exact(x)?x:throw new Exception("Invalid exact live identity");
            if(FieldResidual(x,p).Any(v=>v!=0))throw new InvalidDataException("Bad modular endpoint");
            ModularHits++;
            string key=$"{p}-{string.Concat(x.Chunk(48).Select(t=>Convert.ToHexString(t.Select(v=>(byte)v).ToArray())).Order(StringComparer.Ordinal))}";
            if(Attempted.Contains(key))return null;
            Attempted=Attempted.TakeLast(31).Append(key).ToArray();
            Program.Save(Path.Combine(directory,$"field-{p}-{ModularHits}.json"),new{p,x});
            if(p==2 && !RankBinary.Liftable(x,4,out _,out _))return null;
            Lifts++;
            var proof=LiftField(x,p,out _);
            if(proof!=null&&!Exact(proof))throw new InvalidDataException("Bad lift");
            return proof;
        }

        private int[]? Collect(int slot,int round,List<Candidate> candidates,bool finish){
            if(refine[slot] is {} q && (finish||q.IsCompleted)){
                refine[slot]=null;
                try{
                    var item=q.GetAwaiter().GetResult();
                    var s=item.Value;
                    Iterations[slot]+=Steps;
                    if(!double.IsFinite(s.Relative)||!double.IsFinite(Loss(s.Real)))throw new ArithmeticException("Nonfinite QR");
                    Streams[item.Key]=s;
                    candidates.Add(Make(s.Real,round,item.Parent,s.Imaginary==null?"QR projection":"complex QR projection"));
                }catch(ArithmeticException e){NumericalFailures++;Failure(e);}
            }
            if(recovery[slot] is {} g && (finish||g.IsCompleted)){
                recovery[slot]=null;
                try{
                    var result=g.GetAwaiter().GetResult();
                    var c=Make(result.Refined,round,result.Parent,"schedule refinement");
                    ScheduleTrials[slot]++;GaugeTrials[slot]++;
                    if(c.Loss<result.Parent.Loss){ScheduleGains[slot]++;candidates.Add(c);}
                    if(result.Exact!=null){
                        if(!Exact(result.Exact))throw new InvalidDataException("Bad gauge output");
                        return result.Exact;
                    }
                }catch(ArithmeticException e){NumericalFailures++;Failure(e);}
            }
            if(slot==0 && sat is {} task && (finish||task.IsCompleted)){
                sat=null;
                SatResult result;
                try{result=task.GetAwaiter().GetResult();}
                catch(Exception e)when(e is IOException or TimeoutException or JsonException){
                    SatFailures++;Failure(e);return null;
                }
                SatRuns++;
                SatBest=Math.Min(result.Errors,SatBest??4097);
                if(result.Errors<result.Original)SatGains++;
                if(result.Errors==0)return Lift(result.Values,3,48);
                if(HasProducts(result.Values))Defect.Offer(result.Values);
            }
            return null;
        }

        private void Launch(int slot,int seed,Candidate[] elites,List<Candidate> fresh){
            int rank=47-slot;
            if(refine[slot]==null){
                int lane=(Starts[slot]++%8) switch{0 or 3 or 6=>0,1 or 4=>1,2=>2,5=>3,_=>4};
                string key=Key(rank,lane);
                var parent=lane switch{
                    2=>elites.Where(c=>NormRatio(c.Factors)<=3072).MinBy(c=>c.Loss),
                    3=>elites.Where(c=>NormRatio(c.Factors)<=256).MinBy(c=>c.Loss),
                    4=>fresh.Where(c=>NormRatio(c.Factors)<64).MinBy(c=>c.Loss),
                    _=>elites.FirstOrDefault()
                };
                parent??=fresh.MinBy(c=>c.Loss)!;
                bool keep=Streams.TryGetValue(key,out var current);
                if(lane==0 && keep && parent.Loss<.95*64*current!.Relative*current.Relative)keep=false;
                if(lane==4 || lane>=2 && (Starts[slot]%64<8 || keep&&NormRatio(current!.Real)>(lane==2?3072:256)))
                    keep=false;
                double ridge=lane switch{2=>1e-10,3=>1e-7,4=>1e-9,_=>0};
                if(!keep){
                    current=new(parent.Factors,null,ridge,Math.Sqrt(parent.Loss)/8);
                    sessions[slot].Remove(key);
                }
                // Each slot owns one sequential optimizer. Training operates on
                // copies, so an asynchronous checkpoint never sees mutable factors.
                var input=current!;
                refine[slot]=Task.Run(()=>{
                    var cache=sessions[slot];
                    try{
                        if(!cache.TryGetValue(key,out var session))
                            cache[key]=session=new LiveQR.Session(input.Real,input.Imaginary,input.Ridge);
                        var v=session.Advance(Steps);
                        return new RefinementResult(key,new(v.Real,input.Imaginary==null?null:v.Imaginary,input.Ridge,v.Relative),keep?null:parent);
                    }catch{cache.Remove(key);throw;}
                });
            }
            if(recovery[slot]==null){
                Candidate item=(ScheduleTrials[slot]%4) switch{
                    0=>elites.FirstOrDefault()??fresh.MinBy(c=>c.Loss)!,
                    1=>elites.FirstOrDefault(c=>FitsScale(c.Factors))??fresh.MinBy(c=>c.Loss)!,
                    2=>fresh.MinBy(c=>c.Loss)!,
                    _=>fresh[seed%fresh.Count]
                };
                recovery[slot]=Task.Run(()=>{
                    var refined=LiveSchedule.Refine((double[])item.Factors.Clone(),seed);
                    var exact=LiveGauge.Recover(Loss(refined)<item.Loss?refined:item.Factors);
                    return new Recovery(refined,item,exact);
                });
            }
            if(slot==0 && sat==null && Defect.BestTernary() is {} x){
                var bank=Defect.Pools.Single(s=>s.P==3&&s.Rank==47).Archive;
                if(SatRuns%3!=0 && bank.Length>1)x=Array.ConvertAll(bank[seed%bank.Length].Factors,v=>(int)v);
                sat=Task.Run(()=>Repair(x,seed));
            }
        }

        private void Polish(int slot,int round,Candidate[] elites,List<Candidate> fresh){
            var selection=elites.Take(4).Concat(fresh.OrderBy(x=>x.Loss).Take(60)).DistinctBy(x=>Fingerprint(x.Factors)).ToArray();
            if(selection.Length==0)return;
            int rank=47-slot,n=rank*48;
            var data=new double[n*selection.Length];var stats=new double[selection.Length*5];
            for(int i=0;i<selection.Length;i++)selection[i].Factors.CopyTo(data,i*n);
            fixed(double* a=data,b=stats){
                int rc=PolishDiscovery(a,b,rank,selection.Length,48,1,out float ms);
                if(rc!=0)throw new InvalidOperationException($"CUDA L-BFGS error {rc}");
                PolishMs+=ms;
            }
            Polished[slot]+=selection.Length;
            for(int i=0;i<selection.Length;i++){
                double loss=stats[5*i+1];
                if(!double.IsFinite(loss)||Math.Abs(stats[5*i]-selection[i].Loss)>1e-8*(1+selection[i].Loss))
                    throw new InvalidDataException("L-BFGS initial loss mismatch");
                if(loss>=selection[i].Loss)continue;
                var x=Make(data.AsSpan(n*i,n).ToArray(),round,selection[i],"GPU L-BFGS");
                if(!double.IsFinite(x.Loss)||Math.Abs(x.Loss-loss)>1e-9*(1+loss))
                    throw new InvalidDataException("L-BFGS replay mismatch");
                if(x.Loss>=selection[i].Loss)continue;
                fresh.Add(x);Improvements[slot]++;
            }
        }

        public int[]? Tick(int rank,int round,int campaignSeed,Candidate[] elites,List<Candidate> fresh,int? verified){
            int slot=47-rank;
            Visits[slot]++;
            int seed=unchecked(campaignSeed+round*1640531527)&int.MaxValue;
            int ceiling=verified??48;
            var hit=Collect(slot,round,fresh,false);
            if(hit!=null)return hit;
            if(OrbitBatches[slot]<5 || Visits[slot]%6==0){
                string[] names=["SkewS3","Split","Cycle","Skew","SplitS3"];
                string label=$"{names[OrbitBatches[slot]++%names.Length]}-{rank}";
                if(!templates.TryGetValue(label,out var t))templates[label]=t=LiveTemplate.Read(label,rank);
                var endpoint=t.Search(OrbitLeaders.GetValueOrDefault(label)??t.Seed,seed);
                OrbitMs+=endpoint.Ms;
                OrbitLeaders[label]=endpoint.Best;
                fresh.Add(Make(endpoint.Best,round,null,"projected "+label));
            }
            Launch(slot,seed,elites,fresh);
            Polish(slot,round,elites,fresh);
            double loss=fresh.Min(x=>x.Loss);
            if(loss<RankBest[slot]){
                Records[slot]++;
                RankBest[slot]=loss;
            }
            // Discrete experiments compete for bounded time. In particular,
            // known binary returns do not trigger more walks or more lifts.
            long total=Visits.Sum();
            double spent=Elapsed.Sum();
            if(total<=12 || DefectMs<spent*.18){
                var timer=Stopwatch.StartNew();
                int p=(Projections[slot]++%3) switch{0=>3,1=>5,_=>101};
                var v=Defect.Step(p,rank,seed,1024);
                DefectMs+=timer.Elapsed.TotalMilliseconds;
                hit=Lift(v,p,ceiling);
                if(hit!=null)return hit;
            }
            if(ceiling==48 && (total<=12 || WalkMs<spent*.06)){
                var timer=Stopwatch.StartNew();
                var v=Walk.Step(seed,4096,out int p);
                WalkMs+=timer.Elapsed.TotalMilliseconds;
                hit=Lift(v,p,ceiling);
                if(hit!=null)return hit;
            }
            return null;
        }

        public List<int[]> Drain(Candidate[][] population,Progress[] history,int round){
            List<int[]> proofs=[];
            for(int slot=0;slot<2;slot++){
                List<Candidate> last=[];
                if(Collect(slot,round,last,true) is {} proof)proofs.Add(proof);
                foreach(var c in last){
                    if(c.Loss<RankBest[slot]){Records[slot]++;RankBest[slot]=c.Loss;}
                    if(Reconstruct(c.Factors) is {} exact && Exact(exact))proofs.Add(exact);
                }
                if(last.Count>0)population[slot]=SelectPopulation(population[slot].Concat(last),history[slot]);
            }
            return proofs;
        }
    }
}
