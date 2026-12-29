using System.Text.Json;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Theorem 4 partial-identity ancestor distance constraint:
        // Protected F7 Split & Skew require >= 11 changed products over F_7 (Theorem 4(2));
        // Prime lane F7 Skew (F_7) & Prime lane F11 Split (F_11) require >= 10 changed products (Theorem 4(1)).
        private sealed record PartialAncestorRef(int P, int RequiredChangesFrom47, Dictionary<string, int> CanonicalCounts);

        private static readonly Lazy<PartialAncestorRef[]> PartialAncestorRefs = new(LoadPartialAncestorRefs);

        private static string CanonicalProductKey(ReadOnlySpan<int> prod48, int p)
        {
            Span<byte> buf = stackalloc byte[49];
            int totalScale = 1;
            for (int a = 0; a < 3; a++)
            {
                var leg = prod48.Slice(16 * a, 16);
                int first = -1;
                for (int i = 0; i < 16; i++)
                {
                    if (Mod(leg[i], p) != 0)
                    {
                        first = i;
                        break;
                    }
                }
                if (first < 0)
                    return "";
                int fv = Mod(leg[first], p);
                totalScale = totalScale * fv % p;
                int inv = Reciprocal(fv, p);
                for (int i = 0; i < 16; i++)
                    buf[16 * a + i] = (byte)(Mod(leg[i], p) * inv % p);
            }
            buf[48] = (byte)totalScale;
            return Convert.ToHexString(buf);
        }

        private static PartialAncestorRef[] LoadPartialAncestorRefs()
        {
            if (!File.Exists("fixtures/partial.json"))
                return [];
            using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/partial.json"));
            var raw = doc.RootElement.EnumerateArray().Select(row =>
                row.GetProperty("terms").Deserialize<int[][][]>()!
                    .SelectMany(term => term.SelectMany(leg => leg)).ToArray()).ToArray();
            if (raw.Length < 4)
                return [];

            var specs = new (int Idx, int P, int Req)[]
            {
                (0, 7, 11),  // Protected F7 Split: Theorem 4(2) >= 11
                (1, 7, 11),  // Protected F7 Skew:  Theorem 4(2) >= 11
                (2, 7, 10),  // Prime lane F7 Skew: Theorem 4(1) >= 10
                (3, 11, 10), // Prime lane F11 Split: Theorem 4(1) >= 10
            };
            var list = new List<PartialAncestorRef>(specs.Length);
            foreach (var (idx, p, req) in specs)
            {
                var counts = new Dictionary<string, int>(47, StringComparer.Ordinal);
                int[] terms = raw[idx];
                for (int t = 0; t < terms.Length; t += Width)
                {
                    string key = CanonicalProductKey(terms.AsSpan(t, Width), p);
                    if (key.Length > 0)
                        counts[key] = counts.GetValueOrDefault(key) + 1;
                }
                list.Add(new(p, req, counts));
            }
            return [.. list];
        }

        // Returns (UnchangedCoreMask, MinCoreDropsRequired) where every exact repair window S
        // must satisfy PopCount(S & UnchangedCoreMask) >= MinCoreDropsRequired.
        internal static (ulong CoreMask, int MinCoreDrops) DetectPartialAncestorConstraint(
            ReadOnlySpan<int> x, int p, int[]? basisInv48 = null)
        {
            if (p is not (7 or 11))
                return (0UL, 0);
            var refs = PartialAncestorRefs.Value;
            if (refs.Length == 0)
                return (0UL, 0);

            var (m1, d1) = CheckFrame(x, p, refs);
            if (basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48))
            {
                int[] orig = UnapplyBasisFrame(x, basisInv48, p);
                var (m2, d2) = CheckFrame(orig, p, refs);
                if (d2 > d1)
                    return (m2, d2);
            }
            return (m1, d1);

            static (ulong Mask, int Need) CheckFrame(ReadOnlySpan<int> cand, int prime, PartialAncestorRef[] allRefs)
            {
                int n = cand.Length / Width;
                ulong bestMask = 0;
                int bestNeed = 0;
                var keys = new string[n];
                for (int t = 0; t < n; t++)
                    keys[t] = CanonicalProductKey(cand.Slice(Width * t, Width), prime);

                foreach (var r in allRefs)
                {
                    if (r.P != prime)
                        continue;
                    var rem = new Dictionary<string, int>(r.CanonicalCounts, StringComparer.Ordinal);
                    ulong matched = 0;
                    int shared = 0;
                    for (int t = 0; t < n; t++)
                    {
                        string k = keys[t];
                        if (k.Length > 0 && rem.TryGetValue(k, out int c) && c > 0)
                        {
                            rem[k] = c - 1;
                            matched |= 1UL << t;
                            shared++;
                        }
                    }
                    int maxRetainable = 47 - r.RequiredChangesFrom47;
                    int needDrops = shared - maxRetainable;
                    if (needDrops > bestNeed)
                    {
                        bestNeed = needDrops;
                        bestMask = matched;
                    }
                }
                return (bestMask, bestNeed);
            }
        }
    }
}
