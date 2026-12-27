internal static unsafe partial class RankGpu
{
    // One allocation window spans eight seconds of recorded CUDA work.
    // Deficits integrate the share in effect at dispatch, so changing a target
    // never requests a catch-up batch for hours of historical GPU time.
    private sealed class LiveAllocation : System.Text.Json.Serialization.IJsonOnDeserialized
    {
        private const int ScaledEngine=6,BoostWindows=6;
        private static readonly double[] Baseline=[35,27,12,10,2,12,2];
        private static readonly double[] Floors=[20,15,6,3,1,6];
        public int? FirstRound { get; set; }
        public long Windows { get; set; }
        public long ScaledUntilWindow { get; set; }
        public double[] Targets { get; set; } = [..Baseline];
        public double[] Credit { get; set; } = new double[7];
        public double[] Work { get; set; } = new double[7];
        public double[] Host { get; set; } = new double[7];
        public double[] WindowMs { get; set; } = new double[7];
        public double[] WindowCost { get; set; } = new double[7];
        public double[] Signal { get; set; } = new double[7];
        public double[] Rate { get; set; } = new double[7];
        public double[] LifetimeReward { get; set; } = new double[7];
        public int[] Nontrivial
        {
            get;
            set => field=value.Length==6?[..value,4097,4097]:value;
        } = Enumerable.Repeat(4097,8).ToArray();
        public long[] TierRecords { get; set; } = new long[7];
        public bool Promoted { get; set; }

        public double[] Assisted {get;set;}=new double[7];
        public long CpuRecords {get;set;}

        void System.Text.Json.Serialization.IJsonOnDeserialized.OnDeserialized()
        {
            // Reprice legacy seven-engine checkpoints without discarding
            // accumulated deficits or the partial measurement window.
            if(Targets.Length==Baseline.Length)Rebalance();
        }

        public void Attribute(Candidate c,int owner,double gain)
        {
            if(gain<1e-6)return;
            if(owner<0)CpuRecords++;
            if(c.Trace is not {} trace)return;
            int mask=Provenance(trace);
            var ancestors=Enumerable.Range(0,Baseline.Length).Where(i=>i!=owner && (mask&(1<<i))!=0).ToArray();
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
            for (int i=first;i<Baseline.Length;i++) if (Work[i]==0) return i;
            int best=first;
            for (int i=first+1;i<Baseline.Length;i++) if (Credit[i]>Credit[best]) best=i;
            return best;
        }

        public void Charge(int engine,double ms,double wall,double reward)
        {
            if (!double.IsFinite(ms+wall+reward) || ms<0 || wall<0 || reward<0)
                throw new InvalidDataException("Invalid allocation sample");
            double cost=Math.Max(wall,ms);
            for (int i=0;i<Baseline.Length;i++) Credit[i]+=cost*Targets[i]/100;
            Credit[engine]-=cost;
            Work[engine]+=ms;
            Host[engine]+=wall;
            WindowMs[engine]+=ms;
            WindowCost[engine]+=Math.Max(ms,wall);
            Signal[engine]+=reward;
            LifetimeReward[engine]+=reward;
            // Scaled.Step pays two units per verified new modulus above q.
            // Neither historical rates nor assisted credit can renew this.
            if(engine==ScaledEngine && reward>=2){
                ScaledUntilWindow=Windows+BoostWindows;
                Rebalance();
            }
            if (WindowMs.Sum()<8000) return;
            for (int i=0;i<Baseline.Length;i++)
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
            bool boosted=Windows<ScaledUntilWindow;
            Targets[ScaledEngine]=boosted?10:Baseline[ScaledEngine];
            double spare=100-Targets[ScaledEngine]-Floors.Skip(first).Sum();
            double total=0;
            for (int i=first;i<ScaledEngine;i++)
            {
                double share=Baseline[i]-(boosted && i is 2 or 5?4:0);
                Targets[i]=(share-Floors[i])*(1+Rate[i]);
                total+=Targets[i];
            }
            if (Promoted) Targets[0]=0;
            for (int i=first;i<ScaledEngine;i++) Targets[i]=Floors[i]+spare*Targets[i]/total;
        }

        public double Measure(LiveDefect.Population pool)
        {
            int i=2*(pool.P switch {3=>0,5=>1,101=>2,7=>3,_=>throw new InvalidDataException()})+47-pool.Rank;
            int errors=pool.Archive.Where(e=>!e.Demoted).Min(e=>(int?)e.Errors)??4097;
            int old=Nontrivial[i];
            Nontrivial[i]=Math.Min(old,errors);
            if (old==4097 || errors>=old) return 0;
            return 1+Math.Log((1.0+old)/(1+errors));
        }

        public object Summary(string[] engines)=>new
        {
            FirstRound,Windows,ScaledUntilWindow,CpuRecords,Promoted,Nontrivial,
            engines=engines.Select((name,i)=>new
            {
                name,targetPercent=Targets[i],actualPercent=100*Work[i]/Math.Max(1e-9,Work.Sum()),
                wallPercent=100*Host[i]/Math.Max(1e-9,Host.Sum()),assisted=Assisted[i],kernelMs=Work[i],wallMs=Host[i],reward=LifetimeReward[i],rate=Rate[i],tierRecords=TierRecords[i]
            })
        };
    }
}
