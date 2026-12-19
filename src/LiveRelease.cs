internal static unsafe partial class RankGpu
{
    private sealed partial record LiveTemplate
    {
        // Each catalog basis column comes from one representative and its
        // invertible group images. Products linked by a column move together.
        private int[][] ProductOrbits(){
            var group=Enumerable.Range(0,Rank).ToArray();
            for(int j=0;j<Dim;j++){
                int start=Offsets[j];
                if(start==Offsets[j+1])throw new InvalidDataException("Empty orbit basis column");
                int first=Index[start]/48;
                for(int k=start+1;k<Offsets[j+1];k++){
                    int other=group[Index[k]/48];
                    if(other==group[first])continue;
                    for(int t=0;t<Rank;t++)if(group[t]==other)group[t]=group[first];
                }
            }
            return Enumerable.Range(0,Rank).GroupBy(t=>group[t]).Select(g=>g.ToArray()).ToArray();
        }

        // The first derivative can vanish at a symmetric stationary point.
        // Contract the residual with one unit leg at a time: these matrices
        // couple changes of the other two legs in the second derivative.
        private static double Sensitivity(ReadOnlySpan<double> term,ReadOnlySpan<double> residual){
            double score=0;
            for(int leg=0;leg<3;leg++){
                var x=term.Slice(leg*16,16);
                double square=0;
                foreach(double v in x)square+=v*v;
                if(square==0)continue;
                int stride=leg==0?256:leg==1?16:1;
                double energy=0;
                for(int j=0;j<256;j++){
                    int index=leg==0?j:leg==1?(j/16)*256+j%16:j*16;
                    double value=0;
                    for(int k=0;k<16;k++)value+=x[k]*residual[index+k*stride];
                    energy+=value*value;
                }
                score+=energy/square;
            }
            return score;
        }

        private bool[] SelectRelease(double[] parent,int stage,out double sse){
            if(stage is <1 or >3)throw new ArgumentOutOfRangeException(nameof(stage));
            if(parent.Length!=48*Rank)throw new ArgumentException("Orbit parent size",nameof(parent));
            var residual=new double[4096];
            sse=Loss(parent,residual);
            if(!double.IsFinite(sse))throw new InvalidDataException("Non-finite release parent");
            var projected=new double[parent.Length];
            Project(parent,projected);
            var groups=ProductOrbits();
            int count=groups.Length;
            // Release 1/8, 1/3 and 2/3 of the orbits, rounding up. Keep at
            // least one constrained block until the scheduler's full polish.
            int target=stage switch{1=>(count+7)/8,2=>(count+2)/3,_=>(2*count+2)/3};
            target=Math.Min(target,count-1);
            var released=new bool[Rank];
            var candidates=new List<(int[] Terms,double Score)>();
            foreach(var terms in groups){
                // Recover previously broken constraints from the actual factors.
                // This survives checkpoint serialization and changes of seed.
                bool broken=false;
                double score=0;
                foreach(int t in terms){
                    for(int i=48*t;i<48*(t+1);i++)
                        if(!InSpan(parent[i],projected[i]))broken=true;
                    if(broken)break;
                    score+=Sensitivity(parent.AsSpan(t*48,48),residual);
                }
                if(broken){
                    foreach(int t in terms)released[t]=true;
                    target--;
                }else candidates.Add((terms,score/terms.Length));
            }
            if(target<0)throw new InvalidDataException("Parent exceeds orbit release stage");
            foreach(var group in candidates.OrderByDescending(g=>g.Score).Take(target))
                foreach(int t in group.Terms)released[t]=true;
            return released;
        }

        // Replace the selected orbit blocks by identity columns. The remaining
        // basis columns have disjoint support from those identities, so Q stays
        // orthonormal. The GPU expects Q^T followed by Q in the same CSR arrays.
        private LiveTemplate Relax(bool[] released){
            int n=Rank*48;
            var columns=new int[Dim];
            var offsets=new List<int>{0};
            var index=new List<int>();
            var weights=new List<double>();
            void Entry(int i,double value){
                index.Add(i);
                weights.Add(value);
            }
            for(int j=0;j<Dim;j++){
                bool free=released[Index[Offsets[j]]/48];
                columns[j]=free?-1:offsets.Count-1;
                for(int k=Offsets[j];k<Offsets[j+1];k++){
                    if(released[Index[k]/48]!=free)throw new InvalidDataException("Split product orbit");
                    if(!free)Entry(Index[k],Weights[k]);
                }
                if(!free)offsets.Add(index.Count);
            }
            int identity=offsets.Count-1;
            for(int i=0;i<n;i++)if(released[i/48]){
                Entry(i,1);
                offsets.Add(index.Count);
            }
            int dim=offsets.Count-1;
            for(int i=0;i<n;i++){
                if(released[i/48])Entry(identity++,1);
                else for(int k=Offsets[Dim+i];k<Offsets[Dim+i+1];k++){
                    int column=columns[Index[k]];
                    if(column<0)throw new InvalidDataException("Inconsistent orbit transpose");
                    Entry(column,Weights[k]);
                }
                offsets.Add(index.Count);
            }
            return new LiveTemplate(Rank,dim,Seed,offsets.ToArray(),index.ToArray(),weights.ToArray());
        }
    }
}
