using System.Numerics;
using System.Runtime.CompilerServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        // The fixed complement determines the target. Never reuse a cut
        // after changing the parent, including in exchanges and later steps.
        private static readonly ConditionalWeakTable<Entry, HashSet<ulong>> Cuts = new();

        private static bool Screen(Entry parent, int p, ulong mask, out bool cached)
        {
            var cuts = Cuts.GetOrCreateValue(parent);
            lock (cuts) cached = cuts.Contains(mask);
            if (cached) return true;
            if (!Impossible(parent, p, mask)) return false;
            lock (cuts)
            {
                if (cuts.Count >= 512) cuts.Clear();
                cuts.Add(mask);
            }
            return true;
        }

        // A column is indispensable iff it occurs in no kernel vector.
        // Track the original columns participating in each pivot expansion.
        private static ulong Indispensable(byte[] f, ulong terms, int axis, int p)
        {
            Span<int> basis = stackalloc int[256], v = stackalloc int[16];
            Span<ulong> paths = stackalloc ulong[16];
            paths.Clear();
            ulong dependent = 0;
            int[] inv = InverseFor(p);
            for (ulong bits = terms; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                for (int j = 0; j < 16; j++) v[j] = f[Width * t + 16 * axis + j];
                // Paths store supports only. A union can overestimate the
                // dependent columns, which can only weaken the bound.
                ulong path = 1UL << t;
                for (int i = 0; i < 16; i++)
                {
                    if (v[i] == 0) continue;
                    if (paths[i] == 0)
                    {
                        paths[i] = path;
                        int scale = inv[v[i]];
                        for (int j = i + 1; j < 16; j++) basis[16 * i + j] = v[j] * scale % p;
                        path = 0;
                        break;
                    }
                    path |= paths[i];
                    for (int j = i + 1; j < 16; j++) v[j] = (v[j] + (p - v[i]) * basis[16 * i + j]) % p;
                }
                dependent |= path;
            }
            return terms & ~dependent;
        }

        private static bool Impossible(Entry parent, int p, ulong mask)
        {
            int limit = BitOperations.PopCount(mask);
            if (limit == 0) return parent.Errors != 0;
            // Expand the residual as signed unit products. Every peeled
            // term contributes exactly one to tensor rank. Project one leg
            // to kill a decomposition term outside the remaining span and
            // the second leg to kill the peeled product, fixing the rest.
            byte[] f = parent.Factors;
            int n = f.Length / Width;
            bool expand = n + parent.Errors <= 64;
            if (expand)
            {
                f = new byte[(n + parent.Errors) * Width];
                parent.Factors.CopyTo(f, 0);
                foreach (int h in parent.Support)
                {
                    mask |= 1UL << n;
                    f[n * Width + (h >> 16)] = (byte)(h & 255);
                    f[n * Width + 16 + ((h >> 12) & 15)] = 1;
                    f[n * Width + 32 + ((h >> 8) & 15)] = 1;
                    n++;
                }
                while (mask != 0)
                {
                    ulong a = Indispensable(f, mask, 0, p), b = Indispensable(f, mask, 1, p);
                    ulong separate = (a & b) | ((a | b) & Indispensable(f, mask, 2, p));
                    if (separate == 0) break;
                    limit -= BitOperations.PopCount(separate);
                    if (limit < 0) return true;
                    mask &= ~separate;
                }
            }
            // At rank >= 26 neither projected matrix can exceed its bound.
            if (limit >= 26) return false;
            var goal = new int[4096];
            if (!expand) foreach (int h in parent.Support) goal[h >> 8] = h & 255;
            for (; mask != 0; mask &= mask - 1)
            {
                int t = Width * BitOperations.TrailingZeroCount(mask);
                for (int i = 0; i < 16; i++) if (f[t + i] != 0)
                    for (int j = 0; j < 16; j++) if (f[t + 16 + j] != 0)
                        for (int k = 0; k < 16; k++)
                            goal[256 * i + 16 * j + k] += f[t + i] * f[t + 16 + j] * f[t + 32 + k];
            }
            for (int i = 0; i < goal.Length; i++) goal[i] %= p;
            if (limit == 0) return goal.Any(v => v != 0);
            if (limit < 16)
            {
                Span<int> ranks = stackalloc int[3];
                FlatteningRanks(Sparse(goal), p, ranks);
                if (ranks[0] > limit || ranks[1] > limit || ranks[2] > limit) return true;
            }
            return limit < 24 && RankLineCover.Koszul(goal, p, limit, 3) ||
                RankLineCover.KoszulFive(goal, p, limit, 3) || Substitute(goal, p, limit);
        }
    }
}
