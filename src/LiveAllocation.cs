internal static unsafe partial class RankGpu
{
    // One allocation window spans eight seconds of recorded CUDA work.
    // Deficits integrate the share in effect at dispatch, so changing a target
    // never requests a catch-up batch for hours of historical GPU time.
    private sealed class LiveAllocation
    {
        private static readonly double[] Baseline=[30,15,21,4,8,22];
        private static readonly double[] Floors=[12,7,8,2,3,10];
        public int? FirstRound { get; set; }
        public long Windows { get; set; }
        public double[] Targets { get; set; } = [..Baseline];
        public double[] Credit { get; set; } = new double[6];
        public double[] Work { get; set; } = new double[6];
        public double[] Host { get; set; } = new double[6];
        public double[] WindowMs { get; set; } = new double[6];
        public double[] WindowCost { get; set; } = new double[6];
        public double[] Signal { get; set; } = new double[6];
        public double[] Rate { get; set; } = new double[6];
        public double[] LifetimeReward { get; set; } = new double[6];
        public int[] Nontrivial { get; set; } = Enumerable.Repeat(4097,6).ToArray();
        public long[] TierRecords { get; set; } = new long[6];
        public bool Promoted { get; set; }

        public double[] Assisted {get;set;}=new double[6];
        public long CpuRecords {get;set;}

        public void Attribute(Candidate c,int owner,double gain)
        {
            if(gain<1e-6)return;
            if(owner<0)CpuRecords++;
            if(c.Trace is not {} trace)return;
            var ancestors=trace.Recent.SkipLast(1).Select(e=>e.Operation switch {
                "live ALS seed"=>4,
                "regularized GPU L-BFGS"=>2,
                "GPU complex projection"=>5,
                var name when name.StartsWith("projected ",StringComparison.Ordinal)=>3,
                _=>-1
            }).Where(i=>i>=0 && i!=owner).Distinct().ToArray();
            foreach(int i in ancestors){
                double credit=.25*Math.Min(2,Math.Log(1+100*gain))/ancestors.Length;
                Assisted[i]+=credit;
                Signal[i]+=credit;
                LifetimeReward[i]+=credit;
            }
        }

        public int Next(bool promoted)
        {
            if (promoted!=Promoted)
            {
                Promoted=promoted;
                Array.Clear(Credit);
                Rebalance();
            }
            int first=promoted?1:0;
            for (int i=first;i<6;i++) if (Work[i]==0) return i;
            int best=first;
            for (int i=first+1;i<6;i++) if (Credit[i]>Credit[best]) best=i;
            return best;
        }

        public void Charge(int engine,double ms,double wall,double reward)
        {
            if (!double.IsFinite(ms+wall+reward) || ms<0 || wall<0 || reward<0)
                throw new InvalidDataException("Invalid allocation sample");
            double cost=Math.Max(wall,ms);
            for (int i=0;i<6;i++) Credit[i]+=cost*Targets[i]/100;
            Credit[engine]-=cost;
            Work[engine]+=ms;
            Host[engine]+=wall;
            WindowMs[engine]+=ms;
            WindowCost[engine]+=Math.Max(ms,wall);
            Signal[engine]+=reward;
            LifetimeReward[engine]+=reward;
            if (WindowMs.Sum()<8000) return;
            for (int i=0;i<6;i++)
            {
                // Saturate rewards. A flood of small steps must not starve
                // slow routes or acquire credit for solving a different rank.
                double value=1000*Signal[i]/Math.Max(250,WindowCost[i]);
                Rate[i]=.65*Rate[i]+.35*Math.Min(2,value);
            }
            Windows++;
            Rebalance();
            Array.Clear(WindowMs);
            Array.Clear(WindowCost);
            Array.Clear(Signal);
        }

        private void Rebalance()
        {
            int first=Promoted?1:0;
            double spare=100-Floors.Skip(first).Sum();
            double total=0;
            for (int i=first;i<6;i++)
            {
                Targets[i]=(Baseline[i]-Floors[i])*(1+Rate[i]);
                total+=Targets[i];
            }
            if (Promoted) Targets[0]=0;
            for (int i=first;i<6;i++) Targets[i]=Floors[i]+spare*Targets[i]/total;
        }

        public double Measure(LiveDefect.Population pool)
        {
            int i=2*(pool.P==3?0:pool.P==5?1:2)+47-pool.Rank;
            int errors=pool.Archive.Where(e=>!e.Trap).Min(e=>(int?)e.Errors)??4097;
            int old=Nontrivial[i];
            Nontrivial[i]=Math.Min(old,errors);
            if (old==4097 || errors>=old) return 0;
            return 1+Math.Log((1.0+old)/(1+errors));
        }

        public object Summary(string[] engines)=>new
        {
            FirstRound,Windows,CpuRecords,Promoted,Nontrivial,
            engines=engines.Select((name,i)=>new
            {
                name,targetPercent=Targets[i],actualPercent=100*Work[i]/Math.Max(1e-9,Work.Sum()),
                wallPercent=100*Host[i]/Math.Max(1e-9,Host.Sum()),assisted=Assisted[i],kernelMs=Work[i],wallMs=Host[i],reward=LifetimeReward[i],rate=Rate[i],tierRecords=TierRecords[i]
            })
        };
    }
}
