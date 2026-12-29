internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // Reopen bit 1 in the 4T numerator. Every binary kernel vector
        // gives a 4T identity mod 4 after that edit. Recompute the nonlinear
        // residual and solve the full Jacobian again at each subsequent bit.
        // For 8T, transport the resulting identity by doubling leg A.
        private static void ReopenLift(Lane lane, int q, int[] original, int seed)
        {
            int[] x = original.Select((v, i) => i % 48 < 16 ? v / (q / 4) : v).ToArray();
            var zero = new int[4096];
            int[]? winner = null;
            int best = 4097;
            for (int trial = 0; trial < 96 && best > 0; trial++)
            {
                int start = (seed + trial * 617) % x.Length;
                var kernel = JointCorrections(x, zero, 2, start)!;
                for (int bit = 2; bit <= 4; bit *= 2)
                {
                    var y = x.ToArray();
                    for (int j = 0; j < y.Length; j++)
                        if ((kernel[j] & bit) != 0)
                            y[j] ^= 2;
                    if (!WideEnough(x, y, 2, 2))
                        continue;
                    int depth = 4;
                    for (; depth < 16; depth *= 2)
                    {
                        var r = Residual(y, 4, 2 * depth);
                        if (r.Any(v => v % depth != 0))
                            throw new InvalidDataException("Invalid reopened digit");
                        var fix = JointCorrections(y, r, depth, start);
                        if (fix == null)
                            break;
                        for (int j = 0; j < y.Length; j++)
                            if ((fix[j] & 1) != 0)
                                y[j] ^= depth;
                    }
                    if (depth != 16)
                        continue;
                    for (int j = 0; j < y.Length; j++)
                        if (j % 48 < 16)
                            y[j] *= q / 4;
                    if (!HasProducts(y))
                        continue;
                    var check = Residual(y, q, 8 * q);
                    if (check.Any(v => v % (4 * q) != 0))
                        throw new InvalidDataException("Reopened lift failed replay");
                    int score = check.Count(v => v != 0);
                    if (score >= best)
                        continue;
                    winner = y;
                    best = score;
                }
            }
            if (winner == null)
                return;
            // Refine only after restoring the required depth. Preserve a
            // change in at least two summands at the reopened precision.
            winner = Polish(lane, q, winner, new Random(seed), original);
            best = Residual(winner, q, 8 * q).Count(v => v != 0);
            lane.ReopenHits++;
            lane.ReopenBest = Math.Min(lane.ReopenBest, best);
            Enqueue(lane, winner, best == 0 ? 8 * q : 4 * q, q);
        }

        private static int[] Polish(Lane lane, int q, int[] x, Random rng, int[]? original = null)
        {
            int m = 4 * q;
            var r = Residual(x, q, 2 * m);
            int[] bad = Enumerable.Range(0, r.Length).Where(i => r[i] != 0).ToArray();
            for (int pass = 0; pass < 6 && bad.Length > 0; pass++)
            {
                rng.Shuffle(bad);
                int[]? best = null;
                int score = bad.Length;
                for (int trial = 0; trial < 24 && score > 0; trial++)
                {
                    int a = trial % 3, b = (a + 1 + trial / 3 % 2) % 3;
                    if (original == null)
                        lane.SeedWindows++;
                    if (Coupled(x, m, r, bad[trial % bad.Length], a, b, rng, target: q) is not { } y)
                        continue;
                    var check = Residual(y, q, 2 * m);
                    if (check.Any(v => v % m != 0))
                        throw new InvalidDataException("Lift window lost a lower digit");
                    int errors = check.Count(v => v != 0);
                    if (errors >= score)
                        continue;
                    if (errors > 0 && original != null && !WideEnough(original, y, q / 2, 2))
                        continue;
                    best = y;
                    score = errors;
                }
                if (best == null)
                    break;
                x = best;
                r = Residual(x, q, 2 * m);
                bad = Enumerable.Range(0, r.Length).Where(i => r[i] != 0).ToArray();
                if (original == null)
                    lane.SeedBest = Math.Min(lane.SeedBest, score);
            }
            return x;
        }

        // The numerator is 4T mod 16. Doubling its first leg gives 8T
        // mod 32. The target multiplier stays fixed when opening a digit.
        internal static void ImportLift(Lane lane, int q)
        {
            if (q is not (4 or 8))
                throw new ArgumentOutOfRangeException(nameof(q));
            bool reopen = lane.ReopenImports < lane.SeedImports;
            if ((!reopen && lane.SeedImports >= LiftedSeeds.Length) || lane.Pending.Count >= QueueLimit - 1)
                return;
            int m = 4 * q;
            var data = Convert.FromBase64String(LiftedSeeds[reopen ? lane.ReopenImports : lane.SeedImports]);
            int[] x = data.Select((v, i) => (i % 48 < 16 ? q / 4 : 1) * (v > 16 ? v - 32 : v)).ToArray();
            var r = Residual(x, q, 2 * m);
            int[] bad = Enumerable.Range(0, r.Length).Where(i => r[i] != 0).ToArray();
            if (x.Length != 47 * 48 || !HasProducts(x) || bad.Length != 132 || bad.Any(i => r[i] != m))
                throw new InvalidDataException("Invalid lifted start");
            if (reopen)
            {
                ReopenLift(lane, q, x, 47000 + lane.ReopenImports++);
                return;
            }
            // Imported depth does not earn adaptive scheduling credit.
            lane.HighestModulus = Math.Max(m, lane.HighestModulus);
            Enqueue(lane, x, m, q);
            lane.SeedBest = Math.Min(lane.SeedBest, bad.Length);
            var rng = new Random(4700 + lane.SeedImports++);
            x = Polish(lane, q, x, rng);
            int errors = Residual(x, q, 2 * m).Count(v => v != 0);
            if (errors < 132)
                Enqueue(lane, x, errors == 0 ? 2 * m : m, q);
        }
    }
}
