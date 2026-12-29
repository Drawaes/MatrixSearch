internal static partial class RankGpu
{
    // Vary a different leg of each of three distinct products. Contributions add exactly
    // modulo p, even at intersections of their affected slices. Score the whole move at once.
    private static void JointFieldMove(int[] values, FieldState state, Random rng)
    {
        int p = state.Modulus;
        state.JointTrials++;
        int[] residual = FieldResidual(values, p);
        int[] bad = Enumerable.Range(0, 4096).Where(i => residual[i] != 0).ToArray();
        if (bad.Length == 0)
            return;
        int rank = values.Length / Width, best = int.MaxValue;
        int[]? winner = null;
        for (int probe = 0; probe < 6 && best != 0; probe++)
        {
            int pivot = bad[rng.Next(bad.Length)];
            int[] sites = new int[3], terms = [-1, -1, -1];
            int[] order = Enumerable.Range(0, rank).ToArray();
            rng.Shuffle(order);
            int Coord(int leg, int index) => (index >> (8 - 4 * leg)) & 15;
            int At(int term, int leg, int index) => values[term * Width + 16 * leg + Coord(leg, index)];
            for (int leg = 0; leg < 3; leg++)
            {
                int b = (leg + 1) % 3, c = (leg + 2) % 3;
                int selected = order.Where(t => !terms.Contains(t)).MaxBy(t =>
                    (At(t, b, pivot) != 0 ? 1 : 0) + (At(t, c, pivot) != 0 ? 1 : 0));
                terms[leg] = selected;
                sites[leg] = selected * Width + 16 * leg + Coord(leg, pivot);
            }
            List<(int Error, int X, int Y, int Z)> affected = [];
            for (int j = 0; j < 4096; j++)
            {
                int Effect(int leg) => Coord(leg, j) != Coord(leg, pivot) ? 0 :
                    At(terms[leg], (leg + 1) % 3, j) * At(terms[leg], (leg + 2) % 3, j) % p;
                int x = Effect(0), y = Effect(1), z = Effect(2);
                if ((x | y | z) != 0 || residual[j] != 0)
                    affected.Add((residual[j], x, y, z));
            }
            for (int code = 1; code < p * p * p; code++)
            {
                int x = code % p, y = code / p % p, z = code / (p * p);
                if ((x == 0 ? 1 : 0) + (y == 0 ? 1 : 0) + (z == 0 ? 1 : 0) > 1)
                    continue;
                int score = 0;
                foreach (var a in affected)
                    if ((a.Error - x * a.X - y * a.Y - z * a.Z) % p != 0 && ++score >= best)
                        break;
                if (score >= best)
                    continue;
                int[] trial = (int[])values.Clone();
                for (int k = 0, n = code; k < 3; k++, n /= p)
                    trial[sites[k]] = (trial[sites[k]] + n) % p;
                if (!HasProducts(trial))
                    continue;
                best = score;
                winner = trial;
            }
        }
        if (winner == null)
            return;
        if (CountFieldErrors(winner, p) != best)
            throw new InvalidDataException("Joint residual mismatch");
        // Permit a temporary uphill move. The global incumbent is protected by KeepField.
        int remaining = FieldSweep(winner, p, rng);
        if (remaining < bad.Length)
            state.JointWins++;
        winner.CopyTo(values, 0);
    }
}
