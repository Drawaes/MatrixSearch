using System.Runtime.InteropServices;
using System.Security.Cryptography;

internal static partial class RankGpu
{
    // Exact primitive tensor up to sign, common scale and axis permutation.
    // This bounded cache only diversifies numerical starts. Never use its
    // digest to certify a bound or merge unrestricted leaders.
    private static string ResidualKey(int[] terms, ulong mask)
    {
        var tensor = new Int128[4096];
        foreach (int t in CoreSlots(mask))
        {
            int k = 48 * t;
            for (int i = 0; i < 16; i++)
                if (terms[k + i] != 0)
                    for (int j = 0; j < 16; j++)
                        if (terms[k + 16 + j] != 0)
                        {
                            var ab = (Int128)terms[k + i] * terms[k + 16 + j];
                            for (int l = 0; l < 16; l++)
                                tensor[i * 256 + j * 16 + l] += ab * terms[k + 32 + l];
                        }
        }
        Int128 g = 0;
        foreach (var x in tensor)
        {
            var b = Int128.Abs(x);
            while (b != 0)
                (g, b) = (b, g % b);
            if (g == 1)
                break;
        }
        if (g == 0)
            return "0";
        if (g != 1)
            for (int i = 0; i < tensor.Length; i++)
                tensor[i] /= g;
        var image = new Int128[4096];
        string? best = null;
        foreach (var (a, b, c) in new[] { (256, 16, 1), (256, 1, 16), (16, 256, 1), (16, 1, 256), (1, 256, 16), (1, 16, 256) })
        {
            int sign = 0;
            for (int n = 0; n < 4096; n++)
            {
                var x = tensor[a * (n >> 8) + b * (n >> 4 & 15) + c * (n & 15)];
                if (sign == 0 && x != 0)
                    sign = x < 0 ? -1 : 1;
                image[n] = sign < 0 ? -x : x;
            }
            string key = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(image.AsSpan())));
            if (best == null || string.CompareOrdinal(key, best) < 0)
                best = key;
        }
        return best!;
    }

    private static void RememberResidual(ref CorePlan plan, string key)
    {
        plan = plan with
        {
            ResidualKeys = [.. plan.ResidualKeys.TakeLast(4095), key],
            ResidualAdmissions = plan.ResidualAdmissions + 1
        };
    }

    // Normalize two legs and move their scales to the third. Base five
    // needs fewer than 56 bits for the full 24-digit weighted product.
    private static ulong WeightedTerm(ReadOnlySpan<int> f, int p)
    {
        ulong code = 0;
        int scale = 1;
        for (int a = 0; a < 3; a++)
        {
            int w = scale;
            if (a != 2)
            {
                int i = 0;
                while (i < 8 && f[8 * a + i] == 0)
                    i++;
                if (i == 8)
                    return 0;
                int lead = f[8 * a + i];
                scale = scale * lead % p;
                w = p == 3 ? lead : Reciprocal(lead, p);
            }
            for (int i = 0; i < 8; i++)
                code = code * (uint)p + (uint)(w * f[8 * a + i] % p);
        }
        return code;
    }

    private static readonly Lazy<HashSet<ulong>> OriginalTernary = new(() =>
        FieldControl(3).Chunk(24).Select(t => WeightedTerm(t, 3)).ToHashSet());
    private static readonly Lazy<HashSet<ulong>> OriginalFive = new(() =>
        FieldControl(5).Chunk(24).Select(t => WeightedTerm(t, 5)).ToHashSet());

    private static bool KeepsOriginal(int[] f, int p)
    {
        if (p is not (3 or 5) || f.Length != 360)
            return false;
        var original = p == 3 ? OriginalTernary.Value : OriginalFive.Value;
        for (int j = 0; j < 360; j += 24)
        {
            ulong key = WeightedTerm(f.AsSpan(j, 24), p);
            if (original.Contains(key))
                return true;
        }
        return false;
    }

    private static readonly Lazy<int[]> FiveRanks = new(() => CoreFixture.Value.Directions.Select(v =>
    {
        int[] m = new int[64];
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 64; j++)
                m[j] += v[i] * CoreFixture.Value.Target[64 * i + j];
        return SmallFieldRank(m, 5);
    }).ToArray());
}
