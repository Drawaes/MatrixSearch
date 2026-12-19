internal static unsafe partial class RankGpu
{
    // One allocation window spans eight seconds of recorded CUDA work.
    // Deficits integrate the share in effect at dispatch, so changing a target
    // never requests a catch-up batch for hours of historical GPU time.
    private sealed class LiveAllocation
    {
        private static readonly double[] Baseline=[36,18,29,5,12];
        private static readonly double[] Floors=[20,10,17,3,7];
        public int? FirstRound { get; set; }
        public long Windows { get; set; }
        public double[] Targets { get; set; } = [..Baseline];
        public double[] Credit { get; set; } = new double[5];
        public double[] Work { get; set; } = new double[5];
        public double[] Host { get; set; } = new double[5];
        public double[] WindowMs { get; set; } = new double[5];
        public double[] WindowCost { get; set; } = new double[5];
        public double[] Signal { get; set; } = new double[5];
        public double[] Rate { get; set; } = new double[5];
        public double[] LifetimeReward { get; set; } = new double[5];
        public int[] Nontrivial { get; set; } = Enumerable.Repeat(4097,6).ToArray();
        public long[] TierRecords { get; set; } = new long[5];
        public bool Promoted { get; set; }

        public int Next(bool promoted)
        {
            if (promoted!=Promoted)
            {
                Promoted=promoted;
                Array.Clear(Credit);
                Rebalance();
            }
            int first=promoted?1:0;
            for (int i=first;i<5;i++) if (Work[i]==0) return i;
            int best=first;
            for (int i=first+1;i<5;i++) if (Credit[i]>Credit[best]) best=i;
            return best;
        }

        public void Charge(int engine,double ms,double wall,double reward)
        {
            if (!double.IsFinite(ms+wall+reward) || ms<0 || wall<0 || reward<0)
                throw new InvalidDataException("Invalid allocation sample");
            for (int i=0;i<5;i++) Credit[i]+=ms*Targets[i]/100;
            Credit[engine]-=ms;
            Work[engine]+=ms;
            Host[engine]+=wall;
            WindowMs[engine]+=ms;
            WindowCost[engine]+=Math.Max(ms,wall);
            Signal[engine]+=reward;
            LifetimeReward[engine]+=reward;
            if (WindowMs.Sum()<8000) return;
            for (int i=0;i<5;i++)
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
            for (int i=first;i<5;i++)
            {
                Targets[i]=(Baseline[i]-Floors[i])*(1+Rate[i]);
                total+=Targets[i];
            }
            if (Promoted) Targets[0]=0;
            for (int i=first;i<5;i++) Targets[i]=Floors[i]+spare*Targets[i]/total;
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
            FirstRound,Windows,Promoted,Nontrivial,
            engines=engines.Select((name,i)=>new
            {
                name,targetPercent=Targets[i],actualPercent=100*Work[i]/Math.Max(1e-9,Work.Sum()),
                kernelMs=Work[i],wallMs=Host[i],reward=LifetimeReward[i],rate=Rate[i],tierRecords=TierRecords[i]
            })
        };
    }
}
