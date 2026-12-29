using System.Buffers;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Breaks the 0 x 0 bilinear alternating-least-squares saddle on Screen-viable exact windows:
        // opens minimal 2x2 rank-2 diagonal entries on the non-editable vanishing restricted legs of 1-leg/0-leg window donors
        // so Pass 0's single-leg Jacobian has nonzero columns inside deficient <2, 2, 2> blocks.
        internal static bool TrySeedExactWindowDonors(
            int[] x, int p, ReadOnlySpan<int> ids, ReadOnlySpan<int> axes, Random rng, out int[] seededX)
        {
            seededX = x.ToArray();
            int n = seededX.Length / Width;
            if (n == 0 || ids.Length == 0 || p < 2)
                return false;

            Span<int> slotOf = stackalloc int[64];
            slotOf.Slice(0, n).Fill(-1);
            for (int k = 0; k < ids.Length; k++)
                if ((uint)ids[k] < (uint)n)
                    slotOf[ids[k]] = k;

            bool anyChanged = false;
            for (int pass = 0; pass < 3; pass++)
            {
                bool passSeeded = false;
                for (int b = 0; b < 216; b++)
                {
                    var bc = BlockCoords216[b];
                    int mc = 0;
                    for (int t = 0; t < n; t++)
                    {
                        bool h0 = false, h1 = false, h2 = false;
                        for (int c = 0; c < 4; c++)
                        {
                            if (Mod(seededX[Width * t + bc[0][c]], p) != 0)
                                h0 = true;
                            if (Mod(seededX[Width * t + 16 + bc[1][c]], p) != 0)
                                h1 = true;
                            if (Mod(seededX[Width * t + 32 + bc[2][c]], p) != 0)
                                h2 = true;
                        }
                        int k = slotOf[t];
                        if (k < 0)
                        {
                            if (h0 && h1 && h2)
                                mc++;
                        }
                        else
                        {
                            int e = axes[k];
                            bool frozenOk = e switch { 0 => h1 && h2, 1 => h2 && h0, _ => h0 && h1 };
                            if (frozenOk)
                                mc++;
                        }
                    }
                    if (mc >= 7)
                        continue;

                    int need = 7 - mc;
                    for (int tier = 1; tier >= 0 && need > 0; tier--)
                    {
                        for (int k = 0; k < ids.Length && need > 0; k++)
                        {
                            int t = ids[k];
                            int e = axes[k];
                            int f1 = (e + 1) % 3, f2 = (e + 2) % 3;
                            bool hf1 = false, hf2 = false;
                            for (int c = 0; c < 4; c++)
                            {
                                if (Mod(seededX[Width * t + 16 * f1 + bc[f1][c]], p) != 0)
                                    hf1 = true;
                                if (Mod(seededX[Width * t + 16 * f2 + bc[f2][c]], p) != 0)
                                    hf2 = true;
                            }
                            if (hf1 && hf2)
                                continue;
                            int haveFrozen = (hf1 ? 1 : 0) + (hf2 ? 1 : 0);
                            if (haveFrozen != tier)
                                continue;
                            if (!hf1)
                            {
                                seededX[Width * t + 16 * f1 + bc[f1][0]] = 1 + rng.Next(p - 1);
                                seededX[Width * t + 16 * f1 + bc[f1][3]] = 1 + rng.Next(p - 1);
                            }
                            if (!hf2)
                            {
                                seededX[Width * t + 16 * f2 + bc[f2][0]] = 1 + rng.Next(p - 1);
                                seededX[Width * t + 16 * f2 + bc[f2][3]] = 1 + rng.Next(p - 1);
                            }
                            need--;
                            passSeeded = true;
                            anyChanged = true;
                        }
                    }
                }
                if (!passSeeded)
                    break;
            }

            if (!anyChanged)
                return false;
            if (!FullFeasible(seededX, p))
                (seededX, _, _) = AbsorbAndRefill(seededX, p);
            return FullFeasible(seededX, p);
        }

        // Solve all 16w columns of the fixed-axis window and replay any improvement
        // against the entire tensor. Locked columns contribute no updates.
        internal static bool TrySolveExactWindowLinearClosure(
            int[] x, int p, ReadOnlySpan<int> starts, ReadOnlySpan<int> axes, int[]?[][]? blocks,
            Func<int[], bool>? accept, out int[] solvedX, out int solvedErrors) =>
            TrySolveExactWindowLinearClosure(x, p, starts, axes, blocks, accept, out solvedX, out solvedErrors, out _);

        internal static bool TrySolveExactWindowLinearClosure(
            int[] x, int p, ReadOnlySpan<int> starts, ReadOnlySpan<int> axes, int[]?[][]? blocks,
            Func<int[], bool>? accept, out int[] solvedX, out int solvedErrors, out bool linearConsistent)
        {
            solvedX = x;
            solvedErrors = -1;
            linearConsistent = false;
            int w = starts.Length;
            int cols = 16 * w;
            if (w == 0 || cols > 384 || p is < 2 or > 15)
                return false;

            // At width 24 the upper factor is 148 KB. It need only survive the
            // solve, so return the buffer before invoking any user callback.
            Span<byte> delta = stackalloc byte[cols];
            int remNormal;
            byte[] upper = ArrayPool<byte>.Shared.Rent(cols * (cols + 1));
            bool reducedOk;
            try
            {
                reducedOk = ReduceWindow(x, p, starts, axes, blocks, upper.AsSpan(0, cols * (cols + 1)), delta,
                    out remNormal, out linearConsistent);
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(upper);
            }
            if (!reducedOk)
                return TrySparseWindowCoordinateDescent(x, p, starts, axes, blocks, accept, out solvedX, out solvedErrors);
            if (remNormal == 0 && delta.IndexOfAnyExcept((byte)0) < 0)
            {
                solvedErrors = 0;
                return true;
            }

            int[] cand = x.ToArray();
            for (int j = 0; j < cols; j++)
            {
                int v = delta[j];
                if (v == 0)
                    continue;
                int slot = j / 16, rem = j % 16;
                int start = starts[slot], col = 16 * axes[slot] + rem;
                int[]? image = blocks?[slot]?[col];
                if (image == null)
                    cand[start + col] = (Mod(cand[start + col], p) + v) % p;
                else
                {
                    for (int u = 0; u < image.Length; u++)
                        cand[start + u] = (Mod(cand[start + u], p) + v * Mod(image[u], p)) % p;
                }
            }

            int actualErr = CountFieldErrors(cand, p);
            if (actualErr != remNormal)
                throw new InvalidDataException($"Exact window LU replay mismatch ({actualErr} != {remNormal})");
            if (actualErr > 0 && (!HasProducts(cand) || accept?.Invoke(cand) == false))
                return TrySparseWindowCoordinateDescent(x, p, starts, axes, blocks, accept, out solvedX, out solvedErrors);

            solvedX = cand;
            solvedErrors = actualErr;
            return true;
        }

        // True iff every nonzero residual entry lies in the row support of at least one unlocked
        // single-leg column of the window (starts, axes). Any uncovered residual entry makes A*delta = R inconsistent.
        internal static bool WindowCoversAllResidualCells(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> res,
            ReadOnlySpan<int> starts, ReadOnlySpan<int> axes, int[]?[][]? blocks)
        {
            int w = starts.Length;
            if (w == 0)
                return false;
            for (int u = 0; u < 4096; u++)
            {
                if (Mod(res[u], p) == 0)
                    continue;
                int i0 = u >> 8, i1 = (u >> 4) & 15, i2 = u & 15;
                bool covered = false;
                for (int s = 0; s < w; s++)
                {
                    int ax = axes[s];
                    int ca = ax == 0 ? i0 : ax == 1 ? i1 : i2;
                    if (blocks?[s]?[16 * ax + ca] is { Length: 0 })
                        continue;
                    if (blocks?[s]?[16 * ax + ca] != null)
                    {
                        covered = true;
                        break;
                    }
                    int start = starts[s];
                    int bAx = (ax + 1) % 3, cAx = (ax + 2) % 3;
                    int cb = bAx == 0 ? i0 : bAx == 1 ? i1 : i2;
                    int cc = cAx == 0 ? i0 : cAx == 1 ? i1 : i2;
                    if (Mod(x[start + 16 * bAx + cb], p) != 0 && Mod(x[start + 16 * cAx + cc], p) != 0)
                    {
                        covered = true;
                        break;
                    }
                }
                if (!covered)
                    return false;
            }
            return true;
        }

        // Sparse L0 coordinate + 2-column pair descent on an inconsistent fixed-axis window:
        // lexicographic Gaussian elimination forces ~300 early pivot coordinates to zero and pours
        // fill-in into non-pivot cells, whereas sparse L0 updates harvest genuine partial error drops.
        private static bool TrySparseWindowCoordinateDescent(int[] x, int p, ReadOnlySpan<int> starts,
            ReadOnlySpan<int> axes, int[]?[][]? blocks, Func<int[], bool>? accept,
            out int[] solvedX, out int solvedErrors)
        {
            solvedX = x;
            solvedErrors = -1;
            int w = starts.Length;
            if (w == 0 || p is < 2 or > 15)
                return false;

            int[] cand = x.ToArray();
            int[] res = FieldResidual(cand, p);
            int startErr = res.Length - res.AsSpan().Count(0);
            if (startErr == 0)
                return false;
            int curErr = startErr;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<int> deltas = stackalloc int[p];

            for (int step = 0; step < 12 && curErr > 0; step++)
            {
                int bestPos = -1, bestVal = -1, bestDe = 0;
                for (int s = 0; s < w; s++)
                {
                    int ax = axes[s];
                    int baseOff = starts[s] + 16 * ax;
                    for (int c = 0; c < 16; c++)
                    {
                        if (blocks?[s]?[16 * ax + c] != null)
                            continue;
                        int pos = baseOff + c;
                        int curV = Mod(cand[pos], p);
                        ScoreCoordinateValues(cand, p, res, pos, inv, deltas);
                        for (int nv = 0; nv < p; nv++)
                        {
                            if (nv == curV)
                                continue;
                            if (deltas[nv] < bestDe)
                            {
                                bestDe = deltas[nv];
                                bestPos = pos;
                                bestVal = nv;
                            }
                        }
                    }
                }
                if (bestPos < 0)
                    break;

                int prev = cand[bestPos];
                cand[bestPos] = bestVal;
                if (!HasProducts(cand) || (accept != null && !accept(cand)))
                {
                    cand[bestPos] = prev;
                    break;
                }
                ApplySingleCoordResidualDelta(cand, p, res, bestPos, prev, bestVal);
                curErr += bestDe;
            }

            if (curErr >= startErr)
                return false;
            int verifiedErr = CountFieldErrors(cand, p);
            if (verifiedErr != curErr || verifiedErr >= startErr)
                return false;
            solvedX = cand;
            solvedErrors = verifiedErr;
            return true;
        }

        // Eliminate in product/coordinate order, with the residual as the final
        // column. Every pivot is normalized to one. Store only its nonzero tail.
        private static bool ReduceWindow(int[] x, int p, ReadOnlySpan<int> starts, ReadOnlySpan<int> axes,
            int[]?[][]? blocks, Span<byte> upper, Span<byte> delta, out int remaining, out bool consistent)
        {
            int cols = delta.Length, stride = cols + 1;
            remaining = 0;
            consistent = false;
            upper.Clear();
            delta.Clear();
            Span<byte> inverse = stackalloc byte[16];
            for (int v = 1; v < p; v++)
                inverse[v] = (byte)Reciprocal(v, p);
            Span<byte> mod = stackalloc byte[256];
            for (int i = 0; i < mod.Length; i++)
                mod[i] = (byte)(i % p);

            Span<short> pivotAtCell = stackalloc short[4096];
            pivotAtCell.Fill(-1);
            Span<int> pivotColumn = stackalloc int[cols];
            var tails = new ushort[cols][];
            Span<byte> work = stackalloc byte[4096];
            int rank = 0, initial = 0;

            for (int j = 0; j <= cols; j++)
            {
                if (j == cols)
                {
                    if (rank == 0)
                        return false;
                    int[] residual = FieldResidual(x, p);
                    for (int i = 0; i < work.Length; i++)
                    {
                        work[i] = (byte)residual[i];
                        if (work[i] != 0)
                            initial++;
                    }
                    if (initial == 0)
                    {
                        consistent = true;
                        return true;
                    }
                }
                else
                {
                    int slot = j / 16, axis = axes[slot], coord = j % 16;
                    int[]? image = blocks?[slot]?[16 * axis + coord];
                    if (image is { Length: 0 })
                        continue;
                    work.Clear();
                    if (image == null)
                        AddWindowColumn(x, p, starts[slot], axis, coord, 1, work);
                    else
                        for (int u = 0; u < image.Length; u++)
                        {
                            int scale = Mod(image[u], p);
                            if (scale != 0)
                                AddWindowColumn(x, p, starts[slot] + u / Width * Width, u % Width / 16, u % 16, scale, work);
                        }
                }

                for (int cell = 0; cell < work.Length; cell++)
                {
                    int advance = work[cell..].IndexOfAnyExcept((byte)0);
                    if (advance < 0)
                        break;
                    cell += advance;
                    byte factor = work[cell];
                    int r = pivotAtCell[cell];
                    if (r < 0)
                    {
                        if (j == cols)
                        {
                            remaining++;
                            continue;
                        }
                        pivotAtCell[cell] = (short)rank;
                        pivotColumn[rank] = j;
                        upper[rank * stride + j] = factor;
                        tails[rank++] = PackPivotTail(work, cell + 1, inverse[factor], mod);
                        break;
                    }
                    upper[r * stride + j] = factor;
                    int mult = p - factor;
                    foreach (ushort pair in tails[r])
                    {
                        int target = pair >> 4;
                        work[target] = mod[work[target] + mult * (pair & 15)];
                    }
                }
            }

            consistent = remaining == 0;
            if (remaining >= initial)
                return false;
            for (int r = rank - 1; r >= 0; r--)
            {
                int row = r * stride;
                int rhs = upper[row + cols];
                for (int s = r + 1; s < rank; s++)
                {
                    int col = pivotColumn[s];
                    rhs += (p - upper[row + col]) * delta[col];
                }
                int pivot = pivotColumn[r];
                delta[pivot] = mod[(rhs % p) * inverse[upper[row + pivot]]];
            }
            return true;
        }

        private static ushort[] PackPivotTail(ReadOnlySpan<byte> work, int start, int scale, ReadOnlySpan<byte> mod)
        {
            int count = work.Length - start - work[start..].Count((byte)0);
            if (count == 0)
                return [];
            var packed = new ushort[count];
            int cell = start;
            for (int j = 0; j < count; j++)
            {
                cell += work[cell..].IndexOfAnyExcept((byte)0);
                packed[j] = (ushort)((cell << 4) | mod[work[cell] * scale]);
                cell++;
            }
            return packed;
        }

        private static void AddWindowColumn(int[] x, int p, int start, int axis, int coordinate,
            int scale, Span<byte> work)
        {
            int left = start + 16 * ((axis + 1) % 3), right = start + 16 * ((axis + 2) % 3);
            for (int j = 0; j < 16; j++)
            {
                int b = Mod(x[left + j], p);
                if (b == 0)
                    continue;
                for (int k = 0; k < 16; k++)
                {
                    int c = Mod(x[right + k], p);
                    if (c == 0)
                        continue;
                    int cell = Index47(axis, coordinate, (j << 4) | k);
                    work[cell] = (byte)((work[cell] + scale * b * c) % p);
                }
            }
        }
    }
}
