internal static unsafe partial class RankGpu
{
    private sealed partial class LiveScaled
    {
        // The numerator is 4T mod 16. Doubling its first leg gives 8T
        // mod 32. The target multiplier stays fixed when opening a digit.
        internal static void ImportLift(Lane lane,int q)
        {
            if(q is not (4 or 8))throw new ArgumentOutOfRangeException(nameof(q));
            if(lane.SeedImports>=LiftedSeeds.Length || lane.Pending.Count>=QueueLimit-1)return;
            int m=4*q;
            var data=Convert.FromBase64String(LiftedSeeds[lane.SeedImports]);
            int[] x=data.Select((v,i)=>(i%48<16?q/4:1)*(v>16?v-32:v)).ToArray();
            var r=Residual(x,q,2*m);
            int[] bad=Enumerable.Range(0,r.Length).Where(i=>r[i]!=0).ToArray();
            if(x.Length!=47*48 || !HasProducts(x) || bad.Length!=132 || bad.Any(i=>r[i]!=m))
                throw new InvalidDataException("Invalid lifted start");
            // Imported depth does not earn adaptive scheduling credit.
            lane.HighestModulus=Math.Max(m,lane.HighestModulus);
            Enqueue(lane,x,m,q);
            lane.SeedBest=Math.Min(lane.SeedBest,bad.Length);
            var rng=new Random(4700+lane.SeedImports++);
            for(int pass=0;pass<6 && bad.Length>0;pass++){
                rng.Shuffle(bad);
                int[]? best=null;
                int score=bad.Length;
                for(int trial=0;trial<24 && score>0;trial++){
                    int a=trial%3,b=(a+1+trial/3%2)%3;
                    lane.SeedWindows++;
                    if(Coupled(x,m,r,bad[trial%bad.Length],a,b,rng,target:q) is not {} y)continue;
                    var check=Residual(y,q,2*m);
                    if(check.Any(v=>v%m!=0))throw new InvalidDataException("Lift window lost a lower digit");
                    int errors=check.Count(v=>v!=0);
                    if(errors>=score)continue;
                    best=y;
                    score=errors;
                }
                if(best==null)break;
                x=best;
                r=Residual(x,q,2*m);
                bad=Enumerable.Range(0,r.Length).Where(i=>r[i]!=0).ToArray();
                lane.SeedBest=Math.Min(lane.SeedBest,score);
            }
            if(bad.Length<132)Enqueue(lane,x,bad.Length==0?2*m:m,q);
        }
    }
}
