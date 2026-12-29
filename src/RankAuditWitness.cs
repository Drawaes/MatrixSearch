using System.Numerics;

internal static partial class RankGpu
{
    // In characteristic zero a 240-minor invertible modulo Prime supplies
    // good pivots. Under a 12-term hypothesis each projected rank is <=240.
    // At equality the images are independent, so every summand kills the
    // kernel. The projected pairs must span at least 12 dimensions, since
    // otherwise one can absorb a dependent pair into the third factors.
    private static bool EqualityExclusion(int[] tensor)
    {
        var axes = ModeSupports(tensor);
        if (axes.Any(a => a.Length != 8))
            return false;
        foreach (int axis in new[] { 1, 2, 0 })
        {
            var constraints = new EqualityBasis(64);
            foreach (int seed in new[] { 42, 71, 87 })
                foreach (bool reverse in new[] { false, true })
                {
                    int rank = AddConditions(tensor, axes, axis, reverse, seed, constraints);
                    if (rank > 240 || 64 - constraints.Rank < 12)
                        return true;
                }
        }
        return false;
    }

    private static int AddConditions(int[] tensor, int[][] axes, int axis, bool reverse, int seed, EqualityBasis constraints)
    {
        int[] a = axes[axis], b = axes[(axis + 1) % 3], c = axes[(axis + 2) % 3];
        if (reverse)
            (a, b) = (b, a);
        int Index(int x, int y, int z) => reverse ? SliceIndex(axis, y, x, z) : SliceIndex(axis, x, y, z);
        int[,] p = new int[7, 8];
        long state = seed;
        for (int j = 0; j < 7; j++)
            for (int t = 0; t < 8; t++)
            {
                state = state * 16807 % 2147483647;
                p[j, t] = (int)(state % 101) - 50;
            }
        var cols = Enumerable.Range(0, 128).Where(q => BitOperations.PopCount((uint)q) == 3).ToArray();
        var rows = Enumerable.Range(0, 128).Where(q => BitOperations.PopCount((uint)q) == 4).ToArray();
        var entries = rows.Select(q => Enumerable.Range(0, 7).Where(j => (q & (1 << j)) != 0)
            .Select(j => (j, col: Array.IndexOf(cols, q ^ (1 << j)), sign: 1 - 2 * (BitOperations.PopCount((uint)(q & ((1 << j) - 1))) & 1))).ToArray()).ToArray();
        var kernel = new EqualityBasis(280);
        foreach (var row in entries)
            for (int z = 0; z < 8; z++)
            {
                int[] eq = new int[280];
                foreach (var (j, col, sign) in row)
                    for (int l = 0; l < 8; l++)
                        for (int t = 0; t < 8; t++)
                            eq[col * 8 + l] = (int)((eq[col * 8 + l] + (long)sign * p[j, t] * tensor[Index(a[t], b[l], c[z])]) % Prime);
                kernel.Add(eq);
            }
        if (kernel.Rank != 240)
            return kernel.Rank;
        foreach (var v in kernel.Kernel())
            foreach (var row in entries)
            {
                int[] eq = new int[64];
                foreach (var (j, col, sign) in row)
                    for (int l = 0; l < 8; l++)
                        for (int t = 0; t < 8; t++)
                            eq[reverse ? l * 8 + t : t * 8 + l] += sign * p[j, t] * v[col * 8 + l];
                constraints.Add(eq);
            }
        return kernel.Rank;
    }

    private sealed class EqualityBasis(int dim)
    {
        const int P = Prime;
        readonly int[][] piv = new int[dim][];
        public int Rank { get; private set; }
        public void Add(int[] row)
        {
            for (int i = 0; i < dim; i++)
            {
                int v = (row[i] % P + P) % P;
                if (v == 0)
                    continue;
                if (piv[i] == null)
                {
                    long inv = (long)BigInteger.ModPow(v, P - 2, P);
                    for (int j = i; j < dim; j++)
                        row[j] = (int)(row[j] * inv % P);
                    piv[i] = row;
                    Rank++;
                    return;
                }
                for (int j = i; j < dim; j++)
                    row[j] = (int)((row[j] - (long)v * piv[i][j]) % P);
            }
        }
        public IEnumerable<int[]> Kernel()
        {
            for (int j = 0; j < dim; j++)
                if (piv[j] == null)
                {
                    int[] v = new int[dim];
                    v[j] = 1;
                    for (int i = dim - 1; i >= 0; i--)
                        if (piv[i] != null)
                        {
                            long z = 0;
                            for (int k = i + 1; k < dim; k++)
                                z -= (long)v[k] * piv[i][k];
                            v[i] = (int)(z % P);
                        }
                    yield return v;
                }
        }
    }

    private static bool AuditPossible(int[] tensor, int budget)
    {
        if (CompletionBound(tensor, budget, 7) > budget)
            return false;
        if (budget != 12)
            return true;
        var axes = ModeSupports(tensor);
        for (int h = 0; h < 3; h++)
            if (axes[h].Length >= 8 && axes[(h + 1) % 3].Length * 56 > 420 &&
               axes[(h + 2) % 3].Length * 70 > 420 && WedgeBound(tensor, axes, h, 8, 3, 12) > 12)
                return false;
        return !EqualityExclusion(tensor);
    }

    internal sealed record AuditProof(string Id, int Size, long Offset, ulong Mask, string Test);
    private static void RecheckTwelve(Progress h)
    {
        for (int i = 0; i < h.Audits.Length; i++)
        {
            var a = h.Audits[i];
            if (a is not { Stopped: true, Size: 12 } || a.Supports.Length == 0)
                continue;
            var point = h.Representatives.Concat(h.Frontier).Concat(h.Fewest).FirstOrDefault(p => AuditId(p) == a.Id);
            if (point == null)
                continue;
            ulong mask = a.Supports[^1];
            int[] slots = CoreSlots(mask);
            if (slots.Length != 12)
                continue;
            long offset = a.Offset;
            if (!GroupRange(47, 12, offset, 1).SequenceEqual(slots) ||
               AuditPossible(LocalTensor(point.Values, GridResidual(point.Values, point.D), slots), 12))
                continue;
            bool last = offset + 1 == ChooseCount(47, 12);
            h.Audits[i] = SealAudit(a with
            {
                Size = last ? 13 : 12,
                Offset = last ? 0 : offset + 1,
                Stopped = last,
                Supports = a.Supports.Where(m => m != mask).ToArray()
            });
            h.ReadyAudits = h.ReadyAudits.Where(id => id != a.Id).ToArray();
            h.Rechecked = [.. h.Rechecked, new(a.Id, 12, offset, mask, "exterior8-equality-v1")];
            if (last)
                h.AuditLevels++;
            Console.WriteLine($"Recertified {a.Id} at {offset}, excluded mask {mask}");
        }
    }
}
