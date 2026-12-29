internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // An old parity only counts against a new representative if it
        // still annihilates that representative's own Jacobian.
        internal static int WitnessCost(Elite parent, Lane lane, int q)
        {
            int m = parent.Modulus;
            var x = Array.ConvertAll(parent.Data, b => (int)(sbyte)b);
            var residual = Residual(x, q, 2 * m);
            return lane.Failed.Where(w => w.Modulus == m).SelectMany(w => w.Supports)
                .Count(rows => Compatible(x, residual, m, rows));
        }

        // At m >= 8 a perturbation by m/4 in the binary kernel preserves
        // m/2. Recover m exactly, then screen all three branches against
        // the original failed digit. The parity of the factors is unchanged.
        internal static void RevisitDeep(Lane lane, int q, int seed)
        {
            var failure = lane.DeepFailed[(int)(lane.DeepTrials % lane.DeepFailed.Count)];
            int m = failure.Modulus;
            if (m < 8 || !VerifyObstruction(failure, q))
                throw new InvalidDataException("Invalid deep failure");
            var x = Array.ConvertAll(failure.Data, b => (int)b);
            var random = new Random(seed);
            int start = random.Next(x.Length);
            var kernel = JointCorrections(x, new int[4096], m / 4, start)!;
            lane.DeepTrials++;
            int[]? winner = null;
            int best = 4097;
            foreach (int bit in new[] { 2, 4 })
            {
                int[] y = Array.ConvertAll(x, v => v & (m - 1));
                for (int i = 0; i < x.Length; i++)
                    if ((kernel[i] & bit) != 0)
                        y[i] ^= m / 4;
                if (SamePrefix(x, y, m / 2))
                    continue;
                int[] lower = Residual(y, q, m);
                if (lower.Any(v => v % (m / 2) != 0))
                    throw new InvalidDataException("Lost lower digit");
                if (JointCorrections(y, lower, m / 2, start) is not { } fixes)
                    continue;
                for (int j = 1; j <= 4; j *= 2)
                {
                    var z = y.ToArray();
                    for (int i = 0; i < z.Length; i++)
                        if ((fixes[i] & j) != 0)
                            z[i] ^= m / 2;
                    if (!HasProducts(z))
                        continue;
                    int[] residual = Residual(z, q, 2 * m);
                    if (!ClearsAll(residual, failure))
                        continue;
                    lane.DeepCleared++;
                    int errors = CountNonzero(residual);
                    if (errors >= best)
                        continue;
                    best = errors;
                    winner = z;
                }
            }
            // The two random kernel vectors may miss the relevant
            // direction. Solve the entire projected one-leg system too.
            int axis = random.Next(3);
            for (int j = 0; j < 3 && best > 0; j++)
            {
                if (FiberRepair(failure, q, (axis + j) % 3, random) is not { } y)
                    continue;
                lane.DeepFiberCleared++;
                int errors = Residual(y, q, 2 * m).Count(v => v != 0);
                if (errors >= best)
                    continue;
                best = errors;
                winner = y;
            }
            if (winner == null)
                return;
            int[] r = Residual(winner, q, 2 * m);
            int count = 1 + failure.Additional.Length;
            if (JointCorrections(winner, r, m, start) is { } high)
            {
                var y = winner.ToArray();
                for (int i = 0; i < y.Length; i++)
                    if ((high[i] & 1) != 0)
                        y[i] ^= m;
                if (Residual(y, q, 2 * m).Any(v => v != 0))
                    throw new InvalidDataException("Invalid deep lift");
                lane.DeepRelifts++;
                Enqueue(lane, y, 2 * m, q, true, count);
            }
            else
                Enqueue(lane, winner, m, q, true, count);
        }
    }
}
