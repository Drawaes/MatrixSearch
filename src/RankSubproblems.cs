using System.Numerics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        // 216 coordinate-pair restrictions (I, J, K) in C(4, 2)^3 mapping T_4 to <2, 2, 2>.
        // By Winograd (1971), every exact decomposition over any field requires >= 7 active
        // products (all three restricted 2x2 submatrices nonzero) on each of the 216 blocks.
        internal static readonly int[][] IndexPairs2x2 =
        [
            [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]
        ];

        internal static readonly ushort[] SubmatrixMasks36 = BuildSubmatrixMasks36();
        internal static readonly (int M0, int M1, int M2)[] BlockMaskTriples216 = BuildBlockTriples216();
        internal static readonly int[][][] BlockCoords216 = BuildBlockCoords216();

        private static ushort[] BuildSubmatrixMasks36()
        {
            var masks = new ushort[36];
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                {
                    ushort m = 0;
                    foreach (int i in IndexPairs2x2[r])
                        foreach (int j in IndexPairs2x2[c])
                            m |= (ushort)(1 << (4 * i + j));
                    masks[6 * r + c] = m;
                }
            return masks;
        }

        private static (int M0, int M1, int M2)[] BuildBlockTriples216()
        {
            var triples = new (int, int, int)[216];
            int idx = 0;
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    for (int k = 0; k < 6; k++)
                        triples[idx++] = (6 * i + j, 6 * j + k, 6 * k + i);
            return triples;
        }

        private static int[][][] BuildBlockCoords216()
        {
            var blocks = new int[216][][];
            int idx = 0;
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    for (int k = 0; k < 6; k++)
                    {
                        blocks[idx++] =
                        [
                            RectCoords(IndexPairs2x2[i], IndexPairs2x2[j]),
                            RectCoords(IndexPairs2x2[j], IndexPairs2x2[k]),
                            RectCoords(IndexPairs2x2[k], IndexPairs2x2[i]),
                        ];
                    }
            return blocks;

            static int[] RectCoords(int[] rows, int[] cols)
            {
                int[] res = new int[4];
                int pos = 0;
                foreach (int r in rows)
                    foreach (int c in cols)
                        res[pos++] = 4 * r + c;
                return res;
            }
        }

        internal readonly record struct SubproblemSummary(
            int MinActive,
            int DeficientBlocks,
            int TotalDeficit,
            int WorstBlock,
            bool WorstFromOriginalFrame,
            ulong WorstActiveMask,
            ulong WorstTwoLegDonors,
            ulong WorstOneLegDonors,
            ulong WorstZeroLegDonors,
            ulong[] DeficientActiveMasks,
            int[] DeficientBlockIds);

        internal static int[] IdentityFrame48()
        {
            int[] f = new int[48];
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    f[16 * a + 5 * i] = 1;
            return f;
        }

        internal static bool IsIdentityFrame48(int[]? frame)
        {
            if (frame is not { Length: 48 }) return true;
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        if (frame[16 * a + 4 * i + j] != (i == j ? 1 : 0)) return false;
            return true;
        }

        private static void Invert4x4Mod(ReadOnlySpan<int> mat, Span<int> invOut, int p)
        {
            Span<int> aug = stackalloc int[32];
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 4; j++) aug[8 * i + j] = Mod(mat[4 * i + j], p);
                aug[8 * i + 4 + i] = 1;
            }
            for (int col = 0; col < 4; col++)
            {
                int piv = col;
                while (piv < 4 && aug[8 * piv + col] == 0) piv++;
                if (piv == 4)
                {
                    invOut.Clear();
                    for (int d = 0; d < 4; d++) invOut[5 * d] = 1;
                    return;
                }
                if (piv != col)
                    for (int j = col; j < 8; j++) (aug[8 * col + j], aug[8 * piv + j]) = (aug[8 * piv + j], aug[8 * col + j]);
                int inv = Reciprocal(aug[8 * col + col], p);
                for (int j = col; j < 8; j++) aug[8 * col + j] = aug[8 * col + j] * inv % p;
                for (int i = 0; i < 4; i++)
                {
                    if (i == col || aug[8 * i + col] == 0) continue;
                    int f = aug[8 * i + col];
                    for (int j = col; j < 8; j++) aug[8 * i + j] = Mod(aug[8 * i + j] - f * aug[8 * col + j], p);
                }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    invOut[4 * i + j] = aug[8 * i + 4 + j];
        }

        // Map sheared factors y back to original unsheared coordinates via
        // L_a^{orig} = H_a * L_a * H_{(a+1)%3}^{-1}, where H_a = M_a^{-1} is stored in basisInv48.
        internal static int[] UnapplyBasisFrame(ReadOnlySpan<int> y, int[] basisInv48, int p)
        {
            if (IsIdentityFrame48(basisInv48)) return y.ToArray();
            Span<int> hForward = stackalloc int[48];
            for (int a = 0; a < 3; a++)
                Invert4x4Mod(basisInv48.AsSpan(16 * a, 16), hForward.Slice(16 * a, 16), p);

            int[] orig = new int[y.Length];
            Span<int> tmp = stackalloc int[16];
            for (int t = 0; t < y.Length; t += Width)
            {
                for (int a = 0; a < 3; a++)
                {
                    var hLeft = basisInv48.AsSpan(16 * a, 16);
                    var hRight = hForward.Slice(16 * ((a + 1) % 3), 16);
                    var mat = y.Slice(t + 16 * a, 16);
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++) s += hLeft[4 * i + k] * mat[4 * k + j];
                            tmp[4 * i + j] = s % p;
                        }
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++) s += tmp[4 * i + k] * hRight[4 * k + j];
                            orig[t + 16 * a + 4 * i + j] = s % p;
                        }
                }
            }
            return orig;
        }

        internal static SubproblemSummary Evaluate216SingleFrame(ReadOnlySpan<int> x, ReadOnlySpan<int> residual, bool fromOriginalFrame = false)
        {
            int n = x.Length / Width;
            ulong fullMask = n >= 64 ? ulong.MaxValue : (1UL << n) - 1;
            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            legSubActive.Clear();

            for (int t = 0; t < n; t++)
            {
                ulong bit = 1UL << t;
                for (int a = 0; a < 3; a++)
                {
                    ushort nz = 0;
                    int baseOff = Width * t + 16 * a;
                    for (int c = 0; c < 16; c++)
                        if (x[baseOff + c] != 0) nz |= (ushort)(1 << c);
                    if (nz == 0) continue;
                    int legBase = 36 * a;
                    for (int m = 0; m < 36; m++)
                        if ((nz & SubmatrixMasks36[m]) != 0) legSubActive[legBase + m] |= bit;
                }
            }

            int minActive = n + 1;
            int deficientBlocks = 0;
            int totalDeficit = 0;
            int worstBlock = 0;
            int worstResHits = -1;
            ulong worstActive = 0, worstTwo = 0, worstOne = 0, worstZero = 0;
            var defMasks = new List<ulong>(16);
            var defIds = new List<int>(16);

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong active = l0 & l1 & l2;
                int count = BitOperations.PopCount(active);
                if (count < 7)
                {
                    deficientBlocks++;
                    totalDeficit += 7 - count;
                    defMasks.Add(active);
                    defIds.Add(b);
                }

                int resHits = 0;
                if (!residual.IsEmpty && count <= minActive)
                {
                    var bc = BlockCoords216[b];
                    foreach (int u0 in bc[0])
                        foreach (int u1 in bc[1])
                            foreach (int u2 in bc[2])
                                if (residual[(u0 << 8) | (u1 << 4) | u2] != 0) resHits++;
                }

                if (count < minActive || (count == minActive && resHits > worstResHits))
                {
                    minActive = count;
                    worstResHits = resHits;
                    worstBlock = b;
                    worstActive = active;
                    worstTwo = ((l0 & l1) | (l0 & l2) | (l1 & l2)) & ~active;
                    worstOne = (l0 ^ l1 ^ l2) & ~active;
                    worstZero = fullMask & ~(l0 | l1 | l2);
                }
            }

            return new(
                minActive,
                deficientBlocks,
                totalDeficit,
                worstBlock,
                fromOriginalFrame,
                worstActive,
                worstTwo,
                worstOne,
                worstZero,
                [.. defMasks],
                [.. defIds]);
        }

        internal static SubproblemSummary Evaluate216(ReadOnlySpan<int> x, int p, int[]? basisInv48 = null, ReadOnlySpan<int> residual = default)
        {
            var cur = Evaluate216SingleFrame(x, residual, fromOriginalFrame: false);
            if (basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48))
                return cur;
            int[] origX = UnapplyBasisFrame(x, basisInv48, p);
            int[] origRes = residual.IsEmpty ? [] : FieldResidual(origX, p);
            var orig = Evaluate216SingleFrame(origX, origRes, fromOriginalFrame: true);
            if (orig.DeficientBlocks == 0 && cur.DeficientBlocks == 0)
                return cur with { MinActive = Math.Min(cur.MinActive, orig.MinActive) };

            // Combine deficient active-product constraints from both frames (each product index t is invariant under basis change!).
            var mergedMasks = new List<ulong>(cur.DeficientActiveMasks.Length + orig.DeficientActiveMasks.Length);
            var mergedIds = new List<int>(cur.DeficientBlockIds.Length + orig.DeficientBlockIds.Length);
            var seenMasks = new HashSet<ulong>();
            for (int i = 0; i < cur.DeficientActiveMasks.Length; i++)
                if (seenMasks.Add(cur.DeficientActiveMasks[i]))
                {
                    mergedMasks.Add(cur.DeficientActiveMasks[i]);
                    mergedIds.Add(cur.DeficientBlockIds[i]);
                }
            for (int i = 0; i < orig.DeficientActiveMasks.Length; i++)
                if (seenMasks.Add(orig.DeficientActiveMasks[i]))
                {
                    mergedMasks.Add(orig.DeficientActiveMasks[i]);
                    mergedIds.Add(-1 - orig.DeficientBlockIds[i]);
                }

            bool pickOrigWorst = orig.MinActive < cur.MinActive ||
                (orig.MinActive == cur.MinActive && orig.TotalDeficit > cur.TotalDeficit);
            var chosen = pickOrigWorst ? orig : cur;
            return chosen with
            {
                MinActive = Math.Min(cur.MinActive, orig.MinActive),
                DeficientBlocks = Math.Max(cur.DeficientBlocks, orig.DeficientBlocks),
                TotalDeficit = Math.Max(cur.TotalDeficit, orig.TotalDeficit),
                DeficientActiveMasks = [.. mergedMasks],
                DeficientBlockIds = [.. mergedIds],
            };
        }

        // Necessary condition for an exact single-step replacement on windowMask:
        // for every <2, 2, 2> block b with |A_b| < 7, replacing windowMask leaves |A_b \ windowMask|
        // untouched active products plus at most |windowMask| replaced products, so
        // |A_b \ windowMask| + |windowMask| = |A_b| + |windowMask \ A_b| >= 7  <=>  |windowMask \ A_b| >= 7 - |A_b|.
        internal static bool Violates216BlockCover(ReadOnlySpan<ulong> deficientActiveMasks, ulong windowMask)
        {
            for (int i = 0; i < deficientActiveMasks.Length; i++)
            {
                ulong a = deficientActiveMasks[i];
                int needOutside = 7 - BitOperations.PopCount(a);
                if (needOutside > 0 && BitOperations.PopCount(windowMask & ~a) < needOutside)
                    return true;
            }
            return false;
        }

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
                    if (Mod(leg[i], p) != 0) { first = i; break; }
                }
                if (first < 0) return "";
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
            if (!File.Exists("fixtures/partial.json")) return [];
            using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/partial.json"));
            var raw = doc.RootElement.EnumerateArray().Select(row =>
                row.GetProperty("terms").Deserialize<int[][][]>()!
                    .SelectMany(term => term.SelectMany(leg => leg)).ToArray()).ToArray();
            if (raw.Length < 4) return [];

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
            if (p is not (7 or 11)) return (0UL, 0);
            var refs = PartialAncestorRefs.Value;
            if (refs.Length == 0) return (0UL, 0);

            var (m1, d1) = CheckFrame(x, p, refs);
            if (basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48))
            {
                int[] orig = UnapplyBasisFrame(x, basisInv48, p);
                var (m2, d2) = CheckFrame(orig, p, refs);
                if (d2 > d1) return (m2, d2);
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
                    if (r.P != prime) continue;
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
                    // At most 47 - RequiredChangesFrom47 products of the 47-product partial identity
                    // can remain untouched in any exact <= 47-product decomposition over F_p.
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
