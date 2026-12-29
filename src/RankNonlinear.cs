internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public long ModularBlocks { get; set; }
        public long ModularMatches { get; set; }
        public long ModularLifts { get; set; }
        public long ModularImprovements { get; set; }
    }

    // Enumerate bounded numerator changes in all three legs of two products.
    // The pair must solve the selected equation modulo both primes. Other
    // equations may still fail, so evaluate every retained lift in full.
    private static int[]? NonlinearBlock(int[] input, int d, int round, Progress h, Random rng)
    {
        int scale = Grids.Contains(2 * d) ? 2 : 1;
        int[] f = Array.ConvertAll(input, v => v * scale);
        d *= scale;
        int[] r = GridResidual(f, d);
        var bad = Enumerable.Range(0, 4096).Where(i => r[i] != 0).OrderByDescending(i => CellWeight(i) * Math.Abs((long)r[i])).Take(8).ToArray();
        if (bad.Length == 0)
            return VerifiedGrid(f, d);
        int n = bad[rng.Next(bad.Length)], x = n >> 8, y = 16 + ((n >> 4) & 15), z = 32 + (n & 15);
        var terms = Enumerable.Range(0, f.Length / Width).Select(t => t * Width).ToArray();
        rng.Shuffle(terms);
        int Support(int t) => (f[t + x] != 0 ? 1 : 0) + (f[t + y] != 0 ? 1 : 0) + (f[t + z] != 0 ? 1 : 0);
        var order = terms.OrderByDescending(Support).Take(8).ToArray();
        int a = order[0], b = order[rng.Next(1, order.Length)];
        h.ModularBlocks++;
        int target = r[n] + f[a + x] * f[a + y] * f[a + z] + f[b + x] * f[b + y] * f[b + z];
        var delta = new[] { 0, 1, -1, 2, -2, d, -d }.Distinct().ToArray();
        IEnumerable<(int X, int Y, int Z, int Product, int Cost)> Choices(int t)
        {
            foreach (int i in delta)
                foreach (int j in delta)
                    foreach (int k in delta)
                    {
                        int u = f[t + x] + i, v = f[t + y] + j, w = f[t + z] + k;
                        if (Math.Abs(u) <= d && Math.Abs(v) <= d && Math.Abs(w) <= 64 * d)
                            yield return (u, v, w, u * v * w, Math.Abs(i) + Math.Abs(j) + Math.Abs(k));
                    }
        }
        static (int, int) Key(int v) => (Mod(v, 5), Mod(v, 7));
        var left = Choices(a).ToLookup(t => Key(t.Product));
        var matches = from v in Choices(b)
                      from u in left[Key(target - v.Product)]
                      where u.Product + v.Product == target
                      orderby u.Cost + v.Cost
                      select (u, v);
        double best = SplitCost(r).Energy(d);
        int[]? saved = null;
        foreach (var (u, v) in matches.Take(24))
        {
            h.ModularMatches++;
            var g = (int[])f.Clone();
            (g[a + x], g[a + y], g[a + z]) = (u.X, u.Y, u.Z);
            (g[b + x], g[b + y], g[b + z]) = (v.X, v.Y, v.Z);
            if (!HasProducts(g))
                continue;
            h.ModularLifts++;
            int[] residual = GridResidual(g, d);
            var cost = SplitCost(residual).Energy(d);
            if (cost >= best)
                continue;
            best = cost;
            saved = g;
            if (cost == 0)
                break;
        }
        if (saved == null)
            return null;
        h.ModularImprovements++;
        if (best == 0)
            return VerifiedGrid(saved, d);
        h.BlockParent = RememberRepair(h, saved, d, GridResidual(saved, d), round);
        h.BlockAge = 0;
        // With the nonlinear changes fixed, solve the other two factors in
        // rotation and try a rational reconstruction of the remaining one.
        int[] rational = Array.ConvertAll(saved, v => v * (Scale / d));
        int leg = (int)(h.ModularBlocks % 3);
        if (CompleteLeg(rational, leg) && HasProducts(rational) && Exact(rational))
            return rational;
        return null;
    }
}
