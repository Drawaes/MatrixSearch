internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        public long ShadowBridges { get; set; }
        public long ShadowReturns { get; set; }

        // Find Ai + t Aj = s Ak by Cramer's rule, then check all 16 entries.
        // Every argument is a residue in [0, 2^31-1), so products fit in long.
        private static bool Plane(int[] f, int i, int j, int k, int x, int y, out int t, out int s)
        {
            t = s = 0;
            int Minor(int u, int v) => Residue((long)f[u + x] * f[v + y] - (long)f[u + y] * f[v + x]);
            long det = Minor(i, j), a = Minor(k, j), b = Minor(i, k);
            if (a == 0 || b == 0)
                return false;
            for (int h = 0; h < 16; h++)
                if (Residue(a * f[i + h] + b * f[j + h] - det * f[k + h]) != 0)
                    return false;
            long inv = Invert((int)a);
            t = Residue(b * inv);
            s = Residue(det * inv);
            return true;
        }

        // A split with the forced t makes the first leg proportional to Ak.
        // Immediately shear that pair. The two gamma terms cancel identically.
        private static int[]? Coplanar(int[] f, Random rng, ulong used)
        {
            int n = f.Length / Width;
            int start = rng.Next(n), axis = rng.Next(3);
            for (int r = 0; r < 3; r++)
            {
                int a = (axis + r) % 3 * 16, b = (a + 16) % Width, c = 48 - a - b;
                for (int u = 0; u < n; u++)
                {
                    int ii = (start + u) % n, i = ii * Width;
                    if ((used & 1UL << ii) != 0)
                        continue;
                    int x = f.AsSpan(i + a, 16).IndexOfAnyExcept(0);
                    if (x < 0)
                        continue;
                    for (int v = u + 1; v < n; v++)
                    {
                        int jj = (start + v) % n, j = jj * Width;
                        if ((used & 1UL << jj) != 0)
                            continue;
                        int y = 0;
                        while (y < 16 && Residue((long)f[i + a + x] * f[j + a + y] - (long)f[i + a + y] * f[j + a + x]) == 0)
                            y++;
                        if (y == 16)
                            continue;
                        for (int w = v + 1; w < n; w++)
                        {
                            int kk = (start + w) % n, k = kk * Width;
                            if ((used & 1UL << kk) != 0 ||
                                !Plane(f, i + a, j + a, k + a, x, y, out int t, out int s))
                                continue;
                            long q = rng.Next(2) * 2 - 1, gamma = rng.Next(2) * 2 - 1, coeff = gamma * Invert(s);
                            int[] g = [.. f, .. f.AsSpan(i, Width)];
                            for (int h = 0; h < 16; h++)
                            {
                                g[i + a + h] = Residue(f[i + a + h] + (long)t * f[j + a + h]);
                                g[i + b + h] = Residue(f[i + b + h] + coeff * f[k + b + h]);
                                g[j + b + h] = Residue(f[j + b + h] - q * f[i + b + h]);
                                g[k + c + h] = Residue(f[k + c + h] - gamma * f[i + c + h]);
                                g[f.Length + a + h] = f[j + a + h];
                                g[f.Length + c + h] = Residue(q * f[j + c + h] - (long)t * f[i + c + h]);
                            }
                            return g;
                        }
                    }
                }
            }
            return null;
        }

        internal void ShadowWalk(int[] f, Random random, int[] buffer, int steps, Action<int[]>? check = null)
        {
            int changes = 0;
            int ceiling = steps < 64 ? 50 : random.Next(4) switch { 0 => 49, 1 => 50, _ => 54 };
            ulong used = 0;
            bool above = f.Length > 48 * Width;
            for (int step = 0; step < steps && f.Length >= 48 * Width; step++)
            {
                int axis = random.Next(3);
                int[]? g = null;
                for (int h = 0; h < 3 && g == null; h++)
                    g = ShadowCollapse(f, (axis + h) % 3, buffer);
                int old = f.Length;
                if (g != null)
                    f = g;
                else if (old < ceiling * Width && step < steps - 4 && (step < 2 || random.Next(4) == 0) &&
                         Coplanar(f, random, step == 0 || random.Next(4) == 0 ? used : 0) is { } bridge)
                {
                    for (int i = 0; i < old; i += Width)
                        if (!bridge.AsSpan(i, Width).SequenceEqual(f.AsSpan(i, Width)))
                            used |= 1UL << (i / Width);
                    used |= 1UL << (old / Width);
                    f = bridge;
                    ShadowBridges++;
                }
                else if (ShadowShear(f, random, cancel: step >= steps - 4 || random.Next(4) != 0))
                    ShadowShears++;
                else if ((step == 0 && old < 64 * Width) || (steps >= 64 && step < steps - 4 && old < ceiling * Width))
                {
                    f = ShadowSplit(f, random);
                    ShadowSplits++;
                }
                else
                    break;
                changes++;
                int before = Math.Max(old, f.Length);
                if (!HasProducts(f))
                    f = f.Chunk(Width).Where(HasProducts).SelectMany(t => t).ToArray();
                if (f.Length < before)
                {
                    ShadowDrops += (before - f.Length) / Width;
                    used = 0;
                }
                check?.Invoke(f);
                bool returned = above && f.Length == 48 * Width;
                if (returned)
                    ShadowReturns++;
                above = f.Length > 48 * Width;
                if (f.Length <= 47 * Width || step == 0 || returned || step == 5)
                    HarvestShadow(f);
            }
            if (changes > 1 && f.Length > 47 * Width)
                HarvestShadow(f);
        }
    }
}
