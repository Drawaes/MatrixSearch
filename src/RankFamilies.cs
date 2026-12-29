using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public long FamilySelections { get; set; }
        public long FamilyTies { get; set; }
        public long ConfirmedMaps { get; set; }
        public long StructuralRedirects { get; set; }
        public long RepeatFitsSkipped { get; set; }
        public ulong[] RecentTargets { get; set; } = [];
    }

    // Under a cyclic relabeling or transpose/reversal, a product's three
    // matrix ranks, adjacent contraction ranks and counts of proportional
    // factors merely permute. This key guides allocation, never exclusion.
    private sealed record Family(ulong Key);
    private static readonly ConditionalWeakTable<RepairPoint, Family> Families = new();
    private static ulong FamilyKey(RepairPoint p) => Families.GetValue(p, static x => new(FamilyKey(x.Values, x.D))).Key;
    private static ulong FamilyKey(int[] f, int d)
    {
        int n = f.Length / Width;
        var keys = new ulong[n];
        int[] a = new int[16], b = new int[16];
        int[] labels = new int[3];
        long inv = Inverse(d * d * d);
        for (int i = 0; i < n; i++)
        {
            int trace = 0;
            for (int axis = 0; axis < 3; axis++)
            {
                int offset = i * Width + 16 * axis;
                Array.Copy(f, offset, a, 0, 16);
                int same = 0;
                for (int j = 0; j < n; j++)
                    if (ParallelLeg(f, offset, j * Width + 16 * axis, out _, out _))
                        same++;
                int rank = FieldMatrixRank(a, 4, 4);
                int prev = 0, next = 0;
                for (int side = 0; side < 2; side++)
                {
                    int leg = (axis + 2 + side) % 3;
                    int u = i * Width + 16 * leg, v = i * Width + 16 * ((leg + 1) % 3);
                    Array.Clear(b);
                    for (int r = 0; r < 4; r++)
                        for (int k = 0; k < 4; k++)
                            for (int c = 0; c < 4; c++)
                                b[4 * r + c] += f[u + 4 * r + k] * f[v + 4 * k + c];
                    if (axis == 0 && side == 1)
                        for (int j = 0; j < 16; j++)
                            trace += b[j] * f[i * Width + 32 + (j % 4) * 4 + j / 4];
                    if (side == 0)
                        prev = FieldMatrixRank(b, 4, 4);
                    else
                        next = FieldMatrixRank(b, 4, 4);
                }
                labels[axis] = (same << 9) + 64 * rank + 8 * Math.Min(prev, next) + Math.Max(prev, next);
            }
            Array.Sort(labels);
            ulong key = (ulong)Mod(trace * inv, Prime);
            foreach (int label in labels)
                key = MixGroup(key ^ (uint)label);
            keys[i] = key;
        }
        Array.Sort(keys);
        return keys.Aggregate(0xA0761D6478BD642FUL, (key, v) => MixGroup(key ^ v));
    }

    // f[b] = (num/den) f[a].
    private static bool ParallelLeg(int[] f, int a, int b, out int num, out int den)
    {
        num = den = 0;
        for (int i = 0; i < 16; i++)
        {
            int x = f[a + i], y = f[b + i];
            if ((x == 0) != (y == 0))
                return false;
            if (x == 0)
                continue;
            if (den == 0)
            {
                num = y;
                den = x;
            }
            else if ((long)x * num != (long)y * den)
                return false;
        }
        return den != 0;
    }

    // Match primitive integer directions and the signed product of the
    // removed contents. Equality verifies the full multiset over Q.
    private static string? ProductSignature(int[] f, int d, int offset)
    {
        long scale = 1;
        Span<int> primitive = stackalloc int[Width];
        for (int leg = 0; leg < Width; leg += 16)
        {
            int g = 0, sign = 0;
            for (int i = 0; i < 16; i++)
            {
                int v = f[offset + leg + i];
                if (sign == 0)
                    sign = Math.Sign(v);
                int b = Math.Abs(v);
                while (b != 0)
                    (g, b) = (b, g % b);
            }
            if (g == 0)
                return null;
            g *= sign;
            for (int i = 0; i < 16; i++)
                primitive[leg + i] = f[offset + leg + i] / g;
            scale *= g;
        }
        return (scale * (48 / d) * (48 / d) * (48 / d)) + "/" + string.Join(',', primitive.ToArray());
    }

    private static bool ExplicitMap(RepairPoint from, RepairPoint to)
    {
        if (from.Values.Length != to.Values.Length || FamilyKey(from) != FamilyKey(to))
            return false;
        int n = from.Values.Length / Width;
        var target = Enumerable.Range(0, n).Select(i => ProductSignature(to.Values, to.D, i * Width)!)
            .GroupBy(x => x).ToDictionary(g => g.Key, g => g.Count());
        int[] transformed = new int[Width];
        for (int op = 0; op <= 72; op++)
            for (int permutation = 0; permutation < 6; permutation++)
            {
                bool transpose = permutation >= 3;
                Dictionary<string, int>? remaining = null;
                for (int term = 0; term < n; term++)
                {
                    for (int l = 0; l < 3; l++)
                    {
                        int src = term * Width + 16 * ((permutation + (transpose ? 3 - l : l)) % 3);
                        for (int j = 0; j < 16; j++)
                            transformed[l * 16 + j] = from.Values[src + (transpose ? (j % 4) * 4 + j / 4 : j)];
                    }
                    if (op != 0)
                    {
                        int code = op - 1, axis = code / 24, a = code / 6 % 4, b = (a + 1 + code / 2 % 3) % 4;
                        int u = axis * 16, v = ((axis + 1) % 3) * 16, sign = code % 2 == 0 ? 1 : -1;
                        for (int j = 0; j < 4; j++)
                        {
                            transformed[u + 4 * j + b] += sign * transformed[u + 4 * j + a];
                            transformed[v + 4 * a + j] -= sign * transformed[v + 4 * b + j];
                        }
                    }
                    var key = ProductSignature(transformed, from.D, 0)!;
                    if (!(remaining ?? target).TryGetValue(key, out int count) || count == 0)
                        break;
                    remaining ??= new(target);
                    remaining[key] = count - 1;
                    if (term + 1 == n)
                        return true;
                }
            }
        return false;
    }

    // Prefer independent families while keeping a periodic coordinate control.
    private static RepairPoint DiverseParent(Progress h, RepairPoint[] pool)
    {
        long visit = h.FamilySelections++;
        if (visit % 8 != 7)
            pool = pool.Select(x => Representative(h, x)).DistinctBy(AuditId).ToArray();
        var bins = pool.GroupBy(FamilyKey).ToArray();
        var bin = bins[(int)(visit % bins.Length)].ToArray();
        if (bin.Length == 1)
            return bin[0];
        h.FamilyTies++;
        int index = (int)(visit / bins.Length % bin.Length);
        if (index != 0 && visit % 5 != 0 && ExplicitMap(bin[0], bin[index]))
        {
            h.ConfirmedMaps++;
            if (bins.Length > 1)
                return bins[(int)((visit + 1) % bins.Length)].First();
        }
        return bin[index];
    }
}
