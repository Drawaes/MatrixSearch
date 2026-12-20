internal static unsafe partial class RankGpu
{
    private sealed partial class LiveScaled
    {
        // Each six visits contain a round-robin pass. The other three can
        // follow outstanding lifts and recent records, separately per rank.
        internal int SelectIndex(int slot,long visit)
        {
            int first=(int)(visit%3);
            if(visit%6<3)return first;
            int selected=first;
            double best=0;
            for(int i=0;i<3;i++){
                int index=(first+i)%3,q=2<<index;
                Lane lane=Lanes[slot*3+index];
                int pending=lane.Pending.Count==0?0:lane.Pending[0].Modulus;
                double priority=lane.ProgressVisits+lane.QLifts/(1.0+lane.QAttempts);
                if(pending>=2*q)priority+=16+pending/q;
                else if(pending==q)priority+=1;
                if(priority>best){best=priority;selected=index;}
            }
            return selected;
        }

        // Replaying the same successful low digit many times earns no
        // extra visits. Count only verified new records beyond q or the
        // previous maximum, whichever is higher.
        private static void RecordModulus(Lane lane,int modulus,int q,bool retry)
        {
            if(modulus>Math.Max(q,lane.HighestModulus)){
                lane.Breakthroughs++;
                if(retry)lane.RetryBreakthroughs++;
                lane.ProgressVisits=6;
            }
            lane.HighestModulus=Math.Max(lane.HighestModulus,modulus);
        }

        private static void RecordFrontier(Lane lane,int modulus,int q,int errors)
        {
            if(modulus!=q || errors>=lane.FrontierBest)return;
            if(lane.FrontierBest<4097 && lane.HighestModulus<=q)lane.FrontierRecords++;
            lane.FrontierBest=errors;
        }

        private static void RememberFailure(Lane lane,Obstruction failure)
        {
            var saved=lane.Failed;
            saved.RemoveAll(w=>w.Modulus==failure.Modulus && w.Data.AsSpan().SequenceEqual(failure.Data));
            if(saved.Count>=4){
                int min=saved.Min(w=>w.Modulus);
                if(min>failure.Modulus)return;
                saved.RemoveAt(saved.FindIndex(w=>w.Modulus==min));
            }
            saved.Add(failure);
        }

        internal static Elite SelectParent(Lane lane,long turn,int q)
        {
            // Three of four trials go to the highest surviving precision.
            // Rotate through that group and still revisit count leaders.
            int start=lane.Depths.FindIndex(e=>e.Modulus<=q);
            if(start<0 || turn%4==3)
                return lane.Deleted[(int)((start<0?turn:turn/4)%lane.Deleted.Count)];
            int n=1;
            while(start+n<lane.Depths.Count && lane.Depths[start+n].Modulus==lane.Depths[start].Modulus)n++;
            return lane.Depths[start+(int)((turn-turn/4)%n)];
        }
    }
}
