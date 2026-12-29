using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_rank", EntryPoint = "rank_blocks")]
    private static unsafe partial int BlockKernel(int* f, int* r, int k, int d, int jump, int a, int b, int* halves, int* ids, int count, long* scores, float* ms);

    internal sealed record BlockStats(long Calls = 0, long Tested = 0, long Wins = 0, double Ms = 0);
    internal sealed partial class Progress
    {
        public BlockStats[] WideBlocks { get; set; } = [new(), new()];
        public BlockStats[] DenominatorStats { get; set; } = Grids.Select(_ => new BlockStats()).ToArray();
        public RepairPoint? BlockParent { get; set; }
        public int BlockAge { get; set; }
        public long SkippedLinear { get; set; }
    }

    private static int[] JoinBlocks(int[] keys, int offset)
    {
        const int count = 15625;
        var heads = new Dictionary<int, int>();
        var next = new int[count];
        for (int i = count - 1; i >= 0; i--)
        {
            int k = keys[i * 3];
            if (k < 0)
                continue;
            next[i] = heads.GetValueOrDefault(k, -1);
            heads[k] = i;
        }
        var ids = new List<int>(4096);
        // Bound each bucket so that an easy all-zero signature cannot dominate.
        for (int j = 0; j < count && ids.Count < 4096; j++)
        {
            int right = (j + offset) % count, p = 3 * (right + count);
            if (!heads.TryGetValue(keys[p], out int first))
                continue;
            int kept = 0;
            for (int i = first; i >= 0 && kept < 16 && ids.Count < 4096; i = next[i])
                if (keys[i * 3 + 1] == keys[p + 1] && keys[i * 3 + 2] == keys[p + 2])
                {
                    ids.Add(i);
                    ids.Add(right);
                    kept++;
                }
        }
        return ids.ToArray();
    }

    private static unsafe int[]? BlockSearch(int[] input, int original, int round, Progress h, Random rng, int k, bool check = false)
    {
        var available = Enumerable.Range(0, Grids.Length).Where(i => Grids[i] % original == 0).ToArray();
        int slot = h.ModularBlocks % 3 == 0 ? available[rng.Next(available.Length)] :
            available.MaxBy(i => (h.DenominatorStats[i].Wins + 1.0) / (h.DenominatorStats[i].Calls + 2));
        int d = Grids[slot], jump = rng.Next(2) == 0 ? Math.Max(2, d / 2) : Math.Max(2, d);
        var f = Array.ConvertAll(input, v => v * (d / original));
        int[] r = GridResidual(f, d);
        int[] bad = Enumerable.Range(0, r.Length).Where(i => r[i] != 0).OrderByDescending(i => (long)CellWeight(i) * Math.Abs(r[i])).ToArray();
        if (bad.Length == 0)
            return VerifiedGrid(f, d);
        int a = bad[rng.Next(Math.Min(6, bad.Length))];
        int x = a >> 8, y = (a >> 4) & 15, z = a & 15;
        int b = bad.FirstOrDefault(i => i != a && (i >> 8 == x || ((i >> 4) & 15) == y || (i & 15) == z), a ^ 1);
        int[] order = Enumerable.Range(0, f.Length / Width).ToArray();
        rng.Shuffle(order);
        int Support(int t, int n) => (f[t * Width + (n >> 8)] != 0 ? 1 : 0) + (f[t * Width + 16 + ((n >> 4) & 15)] != 0 ? 1 : 0) + (f[t * Width + 32 + (n & 15)] != 0 ? 1 : 0);
        int[] terms = order.OrderByDescending(t => 2 * Support(t, a) + Support(t, b)).Take(10).ToArray();
        rng.Shuffle(terms.AsSpan(2));
        var local = terms.Take(k).SelectMany(t => f.AsSpan(t * Width, Width).ToArray()).ToArray();
        var keys = new int[3 * 31250];
        float ms = 0, extra = 0;
        fixed (int* g = local, e = r, hits = keys)
            if (BlockKernel(g, e, k, d, jump, a, b, hits, null, 0, null, &ms) != 0)
                throw new InvalidOperationException("CUDA block enumeration failed");
        int[] ids = JoinBlocks(keys, rng.Next(15625));
        int count = ids.Length / 2;
        long[] scores = new long[count * 3];
        if (count != 0)
        {
            fixed (int* g = local, e = r, idx = ids)
            fixed (long* costs = scores)
                if (BlockKernel(g, e, k, d, jump, a, b, null, idx, count, costs, &extra) != 0)
                    throw new InvalidOperationException("CUDA block scoring failed");
        }
        double best = SplitCost(r).Energy(d);
        int[]? saved = null;
        int[] delta = [0, 1, -1, jump, -jump];
        for (int i = 0; i < count; i++)
        {
            GridCost score = new((int)scores[3 * i], (int)scores[3 * i + 1], scores[3 * i + 2]);
            double energy = score.Energy(d);
            if (!check && energy >= best)
                continue;
            int[] g = (int[])f.Clone();
            for (int t = 0; t < k; t++)
            {
                int v = ids[2 * i + t / 2], code = t % 2 == 0 ? v % 125 : v / 125, p = terms[t] * Width;
                g[p + x] += delta[code % 5];
                g[p + 16 + y] += delta[code / 5 % 5];
                g[p + 32 + z] += delta[code / 25];
            }
            var actual = GridResidual(g, d);
            if (actual[a] != 0 || actual[b] != 0 || SplitCost(actual) != score || !HasProducts(g))
                throw new InvalidOperationException("CUDA nonlinear block disagrees with full integer check");
            if (energy < best)
            {
                best = energy;
                saved = g;
            }
        }
        double elapsed = ms + extra;
        BlockStats Update(BlockStats old) => new(old.Calls + 1, old.Tested + count, old.Wins + (saved == null ? 0 : 1), old.Ms + elapsed);
        var blocks = (BlockStats[])h.WideBlocks.Clone();
        blocks[k - 3] = Update(blocks[k - 3]);
        h.WideBlocks = blocks;
        var stats = (BlockStats[])h.DenominatorStats.Clone();
        stats[slot] = Update(stats[slot]);
        h.DenominatorStats = stats;
        h.ModularBlocks++;
        h.ModularMatches += count;
        h.ModularLifts += count;
        if (saved == null)
            return null;
        h.ModularImprovements++;
        if (best == 0)
            return VerifiedGrid(saved, d);
        h.BlockParent = RememberRepair(h, saved, d, GridResidual(saved, d), round);
        h.BlockAge = 0;
        var rational = Array.ConvertAll(saved, v => v * (Scale / d));
        if (CompleteLeg(rational, (int)(h.ModularBlocks % 3)) && HasProducts(rational) && Exact(rational))
            return rational;
        return null;
    }
}
