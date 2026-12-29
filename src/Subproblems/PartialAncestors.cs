using System.Text.Json;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Theorem 4 partial-identity ancestor distance constraint:
        // Protected F7 Split & Skew require >= 11 changed products over F_7 (Theorem 4(2));
        // Prime lane F7 Skew (F_7) & Prime lane F11 Split (F_11) require >= 10 changed products (Theorem 4(1)).
        private sealed record PartialAncestorRef(int P, int RequiredChangesFrom47, Dictionary<PartialProduct, ulong> Slots);

        private static readonly Lazy<PartialAncestorRef[]> PartialAncestorRefs = new(LoadPartialAncestorRefs);

        // Each F7 or F11 coordinate fits in four bits. Make the first two legs
        // monic and carry their scales into the third, giving a lossless key.
        private readonly record struct PartialProduct(ulong A, ulong B, ulong C)
        {
            internal static PartialProduct Create(ReadOnlySpan<int> term, int p)
            {
                int scale = 1;
                ulong a = Pack(term[..16], p, ref scale, monic: true);
                ulong b = Pack(term.Slice(16, 16), p, ref scale, monic: true);
                ulong c = Pack(term.Slice(32, 16), p, ref scale, monic: false);
                return a == 0 || b == 0 || c == 0 ? default : new(a, b, c);
            }

            private static ulong Pack(ReadOnlySpan<int> leg, int p, ref int scale, bool monic)
            {
                ulong packed = 0;
                int factor = monic ? 0 : scale;
                for (int i = 0; i < leg.Length; i++)
                {
                    int value = leg[i];
                    if ((uint)value >= (uint)p)
                        value = Mod(value, p);
                    if (value == 0)
                        continue;
                    if (factor == 0)
                    {
                        factor = Reciprocal(value, p);
                        scale = scale * value % p;
                    }
                    packed |= (ulong)(value * factor % p) << (4 * i);
                }
                return packed;
            }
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
                var slots = new Dictionary<PartialProduct, ulong>(47);
                int[] terms = raw[idx];
                if (terms.Length != 47 * Width)
                    throw new InvalidDataException("A partial ancestor must contain exactly 47 products.");
                for (int t = 0; t < 47; t++)
                {
                    var key = PartialProduct.Create(terms.AsSpan(t * Width, Width), p);
                    if (key != default)
                        slots[key] = slots.GetValueOrDefault(key) | (1UL << t);
                }
                list.Add(new(p, req, slots));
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
                Span<int> orig = x.Length <= 64 * Width ? stackalloc int[x.Length] : new int[x.Length];
                RestoreOriginalFrame(x, basisInv48, p, orig);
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
                Span<PartialProduct> keys = n <= 64 ? stackalloc PartialProduct[n] : new PartialProduct[n];
                for (int t = 0; t < n; t++)
                    keys[t] = PartialProduct.Create(cand.Slice(Width * t, Width), prime);

                foreach (var r in allRefs)
                {
                    if (r.P != prime)
                        continue;
                    ulong used = 0, matched = 0;
                    int shared = 0;
                    for (int t = 0; t < n; t++)
                    {
                        if (!r.Slots.TryGetValue(keys[t], out ulong slots))
                            continue;
                        // Match each occurrence at most once, even when products repeat.
                        ulong available = slots & ~used;
                        if (available == 0)
                            continue;
                        used |= available & unchecked(0UL - available);
                        matched |= 1UL << t;
                        shared++;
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
