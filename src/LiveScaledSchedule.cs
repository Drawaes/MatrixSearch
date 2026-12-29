internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // Each six visits contain a round-robin pass. The other three can
        // follow outstanding lifts and recent records, separately per rank.
        internal int SelectIndex(int slot, long visit)
        {
            int first = (int)(visit % 3);
            if (visit % 6 < 3)
                return first;
            int selected = first;
            double best = 0;
            for (int i = 0; i < 3; i++)
            {
                int index = (first + i) % 3, q = 2 << index;
                Lane lane = Lanes[slot * 3 + index];
                int pending = lane.Pending.Count == 0 ? 0 : lane.Pending[0].Modulus;
                double priority = lane.ProgressVisits + lane.QLifts / (1.0 + lane.QAttempts);
                if (pending >= 2 * q)
                    priority += 16 + pending / q;
                else if (pending == q)
                    priority += 1;
                if (priority > best)
                {
                    best = priority;
                    selected = index;
                }
            }
            return selected;
        }

        // Replaying the same successful low digit many times earns no
        // extra visits. Count only verified new records beyond q or the
        // previous maximum, whichever is higher.
        private static void RecordModulus(Lane lane, int modulus, int q, bool retry)
        {
            if (modulus > Math.Max(q, lane.HighestModulus))
            {
                lane.Breakthroughs++;
                if (retry)
                    lane.RetryBreakthroughs++;
                lane.ProgressVisits = 6;
            }
            lane.HighestModulus = Math.Max(lane.HighestModulus, modulus);
        }

        private static void RecordFrontier(Lane lane, int modulus, int q, int errors)
        {
            if (modulus != q || errors >= lane.FrontierBest)
                return;
            if (lane.FrontierBest < 4097 && lane.HighestModulus <= q)
                lane.FrontierRecords++;
            lane.FrontierBest = errors;
        }

        // The certificate bundle identifies the obstruction independently
        // of factor order, gauge and the order in which rows were found.
        internal static bool SameObstruction(Obstruction a, Obstruction b)
            => a.Modulus == b.Modulus && a.Additional.Length == b.Additional.Length &&
                a.Supports.All(rows => b.Supports.Any(other => rows.AsSpan().SequenceEqual(other)));

        internal static void RememberFailure(Lane lane, Obstruction failure)
            => RememberFailure(lane.Failed, failure);

        private static void RememberFailure(List<Obstruction> saved, Obstruction failure)
        {
            saved.RemoveAll(w => w.Modulus == failure.Modulus &&
                (w.Data.AsSpan().SequenceEqual(failure.Data) || SameObstruction(w, failure)));
            // Compact duplicate bundles inherited from old checkpoints
            // before evicting a distinct witness.
            for (int i = saved.Count - 2; i >= 0; i--)
                for (int j = i + 1; j < saved.Count; j++)
                    if (SameObstruction(saved[i], saved[j]))
                    {
                        saved.RemoveAt(i);
                        break;
                    }
            if (saved.Count >= 4)
            {
                int min = saved.Min(w => w.Modulus);
                if (min > failure.Modulus)
                    return;
                saved.RemoveAt(saved.FindIndex(w => w.Modulus == min));
            }
            saved.Add(failure);
        }

        internal static Elite SelectParent(Lane lane, long turn, int q)
        {
            // On one turn in four, compare the number of surviving
            // contradictions before using raw precision to break ties.
            if (turn % 4 == 0 && lane.Failed.Count != 0)
            {
                var bank = lane.Depths.Concat(lane.Deleted).Where(e => e.Modulus <= q);
                var ranked = bank.OrderByDescending(e => e.Modulus)
                    .ThenBy(e => WitnessCost(e, lane, q)).ThenBy(e => e.Precision);
                if (ranked.FirstOrDefault() is { } chosen)
                {
                    lane.WitnessSelections++;
                    return chosen;
                }
            }
            // Other trials rotate through the highest surviving precision.
            // Every fourth trial still revisits the count leaders.
            int start = lane.Depths.FindIndex(e => e.Modulus <= q);
            if (start < 0 || turn % 4 == 3)
                return lane.Deleted[(int)((start < 0 ? turn : turn / 4) % lane.Deleted.Count)];
            int n = 1;
            while (start + n < lane.Depths.Count && lane.Depths[start + n].Modulus == lane.Depths[start].Modulus)
                n++;
            return lane.Depths[start + (int)((turn - turn / 4) % n)];
        }
    }
}
