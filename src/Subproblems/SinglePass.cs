using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Bitmask O(216) check of Proposition 4: counts <2, 2, 2> blocks b where |A_b^{(3)}(P)| + |A_b^{(2)}(P)| < 7,
        // proving no single-leg-per-product pass (even editing all R products simultaneously) can reach 7 active products on b.
        internal static int CountOnePassUnreachableBlocks(ReadOnlySpan<int> x, int p)
        {
            int n = x.Length / Width;
            if (n == 0 || p < 2)
                return 0;
            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            FillSubmatrixActivity(x, legSubActive, p);

            int unreachable = 0;
            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong ge2 = (l0 & l1) | (l0 & l2) | (l1 & l2);
                if (BitOperations.PopCount(ge2) < 7)
                    unreachable++;
            }
            return unreachable;
        }

        // Exact one-pass necessary condition for a single-leg GPU PrepareJoint solve (x, p, starts, axes, blocks):
        // accounts for frozen products outside `starts`, the two frozen legs on every editable product in `starts`,
        // and per-coordinate locks in `blocks` across all 216 <2, 2, 2> subproblems (activity >= 7, 4D leg spans = 4,
        // and 16D paired-column Winograd ranks >= 7). Applies strictly to that single pass (subsequent passes rotate axes).
        internal static bool CanCloseAll216InOnePass(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> starts,
            ReadOnlySpan<int> axes, int[]?[][]? blocks, out int obstructedBlocks)
        {
            obstructedBlocks = 0;
            int n = x.Length / Width;
            if (n == 0 || p < 2)
                return true;
            Span<int> editSlot = stackalloc int[64];
            editSlot.Slice(0, n).Fill(-1);
            for (int k = 0; k < starts.Length; k++)
            {
                int t = starts[k] / Width;
                if ((uint)t < (uint)n)
                    editSlot[t] = k;
            }

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            FillSubmatrixActivity(x, legSubActive, p);

            Span<int> maxProds = stackalloc int[64];
            Span<sbyte> prodEditAxis = stackalloc sbyte[64];
            Span<byte> prodFreeMask = stackalloc byte[64];
            Span<int> basis4 = stackalloc int[16];
            Span<bool> piv4 = stackalloc bool[4];
            Span<int> v4 = stackalloc int[4];
            Span<int> basis16 = stackalloc int[7 * 16];
            Span<int> pivCol16 = stackalloc int[7];
            Span<int> row16 = stackalloc int[16];

            static byte ComputeFreeMask4(int[]?[]? slotBlock, int axis, int[] ca)
            {
                if (slotBlock == null)
                    return 0xF;
                byte mask = 0;
                for (int j = 0; j < 16; j++)
                {
                    int col = 16 * axis + j;
                    int[]? img = col < slotBlock.Length ? slotBlock[col] : null;
                    if (img == null)
                    {
                        for (int h = 0; h < 4; h++)
                            if (ca[h] == j)
                                mask |= (byte)(1 << h);
                    }
                    else if (img.Length > 0)
                    {
                        for (int h = 0; h < 4; h++)
                        {
                            int u = 16 * axis + ca[h];
                            if (u < img.Length && img[u] != 0)
                                mask |= (byte)(1 << h);
                        }
                    }
                }
                return mask;
            }

            static bool Insert4(Span<int> v, Span<int> rref, Span<bool> hasPiv, ref int rk, int mod, ReadOnlySpan<int> invTbl)
            {
                for (int c = 0; c < 4; c++)
                {
                    if (!hasPiv[c] || v[c] == 0)
                        continue;
                    int f = v[c];
                    for (int j = c; j < 4; j++)
                        v[j] = Mod(v[j] - f * rref[4 * c + j], mod);
                }
                for (int c = 0; c < 4; c++)
                {
                    if (v[c] == 0)
                        continue;
                    int scale = invTbl[v[c]];
                    for (int j = c; j < 4; j++)
                        rref[4 * c + j] = v[j] * scale % mod;
                    hasPiv[c] = true;
                    rk++;
                    return true;
                }
                return false;
            }

            static void Insert16Cap7(Span<int> v, Span<int> basis, Span<int> pivCols, ref int rk, int mod, ReadOnlySpan<int> invTbl)
            {
                if (rk >= 7)
                    return;
                for (int r = 0; r < rk; r++)
                {
                    int pc = pivCols[r];
                    int f = v[pc];
                    if (f == 0)
                        continue;
                    int bOff = 16 * r;
                    for (int j = pc; j < 16; j++)
                        v[j] = Mod(v[j] - f * basis[bOff + j], mod);
                }
                for (int c = 0; c < 16; c++)
                {
                    if (v[c] == 0)
                        continue;
                    if (rk == 6)
                    {
                        rk = 7;
                        return;
                    }
                    int scale = invTbl[v[c]];
                    int dst = 16 * rk;
                    basis.Slice(dst, 16).Clear();
                    for (int j = c; j < 16; j++)
                        basis[dst + j] = v[j] * scale % mod;
                    pivCols[rk++] = c;
                    return;
                }
            }

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                var bc = BlockCoords216[b];
                int mc = 0;
                for (int t = 0; t < n; t++)
                {
                    ulong bit = 1UL << t;
                    bool h0 = (l0 & bit) != 0, h1 = (l1 & bit) != 0, h2 = (l2 & bit) != 0;
                    int k = editSlot[t];
                    if (k < 0)
                    {
                        if (h0 && h1 && h2)
                        {
                            maxProds[mc] = t;
                            prodEditAxis[mc] = -1;
                            prodFreeMask[mc] = 0;
                            mc++;
                        }
                        continue;
                    }
                    int e = axes[k];
                    bool frozenOk = e switch
                    {
                        0 => h1 && h2,
                        1 => h2 && h0,
                        _ => h0 && h1,
                    };
                    if (!frozenOk)
                        continue;
                    byte fm = ComputeFreeMask4(blocks?[k], e, bc[e]);
                    if (fm == 0)
                    {
                        bool he = e == 0 ? h0 : e == 1 ? h1 : h2;
                        if (he)
                        {
                            maxProds[mc] = t;
                            prodEditAxis[mc] = -1;
                            prodFreeMask[mc] = 0;
                            mc++;
                        }
                    }
                    else
                    {
                        maxProds[mc] = t;
                        prodEditAxis[mc] = (sbyte)e;
                        prodFreeMask[mc] = fm;
                        mc++;
                    }
                }

                if (mc < 7)
                {
                    obstructedBlocks++;
                    continue;
                }

                bool blockBlocked = false;
                for (int a = 0; a < 3 && !blockBlocked; a++)
                {
                    // (1) One-pass 4D local leg span check on mode a.
                    basis4.Clear();
                    piv4.Clear();
                    int fixedSpanRk = 0;
                    int editOnA = 0;
                    var ca = bc[a];
                    for (int idx = 0; idx < mc; idx++)
                    {
                        if (prodEditAxis[idx] == a)
                        {
                            editOnA++;
                            continue;
                        }
                        if (fixedSpanRk < 4)
                        {
                            int off = Width * maxProds[idx] + 16 * a;
                            v4[0] = Mod(x[off + ca[0]], p);
                            v4[1] = Mod(x[off + ca[1]], p);
                            v4[2] = Mod(x[off + ca[2]], p);
                            v4[3] = Mod(x[off + ca[3]], p);
                            Insert4(v4, basis4, piv4, ref fixedSpanRk, p, inv);
                        }
                    }
                    if (fixedSpanRk + editOnA < 4)
                    {
                        blockBlocked = true;
                        break;
                    }
                    if (fixedSpanRk < 4)
                    {
                        int reachSpanRk = fixedSpanRk;
                        for (int idx = 0; idx < mc && reachSpanRk < 4; idx++)
                        {
                            if (prodEditAxis[idx] != a)
                                continue;
                            int off = Width * maxProds[idx] + 16 * a;
                            v4[0] = Mod(x[off + ca[0]], p);
                            v4[1] = Mod(x[off + ca[1]], p);
                            v4[2] = Mod(x[off + ca[2]], p);
                            v4[3] = Mod(x[off + ca[3]], p);
                            Insert4(v4, basis4, piv4, ref reachSpanRk, p, inv);
                            byte fm = prodFreeMask[idx];
                            for (int h = 0; h < 4 && reachSpanRk < 4; h++)
                            {
                                if ((fm & (1 << h)) == 0)
                                    continue;
                                v4.Clear();
                                v4[h] = 1;
                                Insert4(v4, basis4, piv4, ref reachSpanRk, p, inv);
                            }
                        }
                        if (reachSpanRk < 4)
                        {
                            blockBlocked = true;
                            break;
                        }
                    }

                    // (2) One-pass 16D paired-column Winograd rank check on mode a (pairing bAx and cAx).
                    int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                    var cb = bc[bAx];
                    var cc = bc[cAx];
                    int fixedPairRk = 0;
                    int editPairCount = 0;
                    for (int idx = 0; idx < mc; idx++)
                    {
                        sbyte ea = prodEditAxis[idx];
                        if (ea == bAx || ea == cAx)
                        {
                            editPairCount++;
                            continue;
                        }
                        if (fixedPairRk < 7)
                        {
                            int t = maxProds[idx];
                            int offB = Width * t + 16 * bAx, offC = Width * t + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(x[offB + cb[j]], p);
                                for (int k = 0; k < 4; k++)
                                    row16[4 * j + k] = bv * Mod(x[offC + cc[k]], p) % p;
                            }
                            Insert16Cap7(row16, basis16, pivCol16, ref fixedPairRk, p, inv);
                        }
                    }
                    if (fixedPairRk + editPairCount < 7)
                    {
                        blockBlocked = true;
                        break;
                    }
                    if (fixedPairRk < 7)
                    {
                        int reachPairRk = fixedPairRk;
                        for (int idx = 0; idx < mc && reachPairRk < 7; idx++)
                        {
                            sbyte ea = prodEditAxis[idx];
                            if (ea != bAx && ea != cAx)
                                continue;
                            int t = maxProds[idx];
                            int offB = Width * t + 16 * bAx, offC = Width * t + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(x[offB + cb[j]], p);
                                for (int k = 0; k < 4; k++)
                                    row16[4 * j + k] = bv * Mod(x[offC + cc[k]], p) % p;
                            }
                            Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                            byte fm = prodFreeMask[idx];
                            if (ea == bAx)
                            {
                                for (int h = 0; h < 4 && reachPairRk < 7; h++)
                                {
                                    if ((fm & (1 << h)) == 0)
                                        continue;
                                    row16.Clear();
                                    for (int k = 0; k < 4; k++)
                                        row16[4 * h + k] = Mod(x[offC + cc[k]], p);
                                    Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                                }
                            }
                            else
                            {
                                for (int h = 0; h < 4 && reachPairRk < 7; h++)
                                {
                                    if ((fm & (1 << h)) == 0)
                                        continue;
                                    row16.Clear();
                                    for (int j = 0; j < 4; j++)
                                        row16[4 * j + h] = Mod(x[offB + cb[j]], p);
                                    Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                                }
                            }
                        }
                        if (reachPairRk < 7)
                        {
                            blockBlocked = true;
                            break;
                        }
                    }

                    // (3) One-pass local 2x2 cross-flattening matrix-rank-sum >= 8 check on mode a.
                    int maxSigma = 0;
                    for (int idx = 0; idx < mc && maxSigma < 8; idx++)
                    {
                        if (prodEditAxis[idx] == a)
                        {
                            maxSigma += 2;
                            continue;
                        }
                        int off = Width * maxProds[idx] + 16 * a;
                        int det2 = (Mod(x[off + ca[0]], p) * Mod(x[off + ca[3]], p) -
                            Mod(x[off + ca[1]], p) * Mod(x[off + ca[2]], p)) % p;
                        maxSigma += det2 == 0 ? 1 : 2;
                    }
                    if (maxSigma < 8)
                    {
                        blockBlocked = true;
                        break;
                    }
                }

                if (blockBlocked)
                    obstructedBlocks++;
            }

            return obstructedBlocks == 0;
        }
    }
}
