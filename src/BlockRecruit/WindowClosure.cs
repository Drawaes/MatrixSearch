internal static unsafe partial class RankGpu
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
            if (n == 0 || ids.Length == 0 || p < 2) return false;

            Span<int> slotOf = stackalloc int[64];
            slotOf.Slice(0, n).Fill(-1);
            for (int k = 0; k < ids.Length; k++)
                if ((uint)ids[k] < (uint)n) slotOf[ids[k]] = k;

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
                            if (Mod(seededX[Width * t + bc[0][c]], p) != 0) h0 = true;
                            if (Mod(seededX[Width * t + 16 + bc[1][c]], p) != 0) h1 = true;
                            if (Mod(seededX[Width * t + 32 + bc[2][c]], p) != 0) h2 = true;
                        }
                        int k = slotOf[t];
                        if (k < 0)
                        {
                            if (h0 && h1 && h2) mc++;
                        }
                        else
                        {
                            int e = axes[k];
                            bool frozenOk = e switch { 0 => h1 && h2, 1 => h2 && h0, _ => h0 && h1 };
                            if (frozenOk) mc++;
                        }
                    }
                    if (mc >= 7) continue;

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
                                if (Mod(seededX[Width * t + 16 * f1 + bc[f1][c]], p) != 0) hf1 = true;
                                if (Mod(seededX[Width * t + 16 * f2 + bc[f2][c]], p) != 0) hf2 = true;
                            }
                            if (hf1 && hf2) continue;
                            int haveFrozen = (hf1 ? 1 : 0) + (hf2 ? 1 : 0);
                            if (haveFrozen != tier) continue;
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
                if (!passSeeded) break;
            }

            if (!anyChanged) return false;
            if (!FullFeasible(seededX, p))
                (seededX, _, _) = AbsorbAndRefill(seededX, p);
            return FullFeasible(seededX, p);
        }

        // Exact full-window 4096 x (16*w) sparse L*U linear solver over F_p:
        // guarantees exact 0-error closure whenever R(x) lies in the full window Jacobian column space
        // (fixing 47-column subminor blindness) and accepts strict full-window tangential error drops.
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
            if (w == 0 || cols > 384 || p is < 2 or > 15) return false;

            Span<byte> inv = stackalloc byte[16];
            for (int v = 1; v < p; v++) inv[v] = (byte)Reciprocal(v, p);
            Span<byte> modP = stackalloc byte[256];
            for (int u = 0; u < 256; u++) modP[u] = (byte)(u % p);

            var rowsL = new ushort[]?[4096];
            short[] pivRankAtCell = new short[4096];
            Array.Fill(pivRankAtCell, (short)-1);
            int[] pivCol = new int[cols];
            int strideU = cols + 1;
            byte[] upperU = new byte[cols * strideU];
            byte[] work = new byte[4096];
            int rk = 0;

            for (int j = 0; j < cols; j++)
            {
                int slot = j / 16, rem = j % 16;
                int start = starts[slot], axis = axes[slot], col = 16 * axis + rem;
                int[]? image = blocks?[slot]?[col];
                if (image is { Length: 0 }) continue; // Locked coordinate

                Array.Clear(work, 0, 4096);
                int minCell = 4096, maxCell = -1;
                if (image == null)
                {
                    int b = (axis + 1) % 3, c = (axis + 2) % 3;
                    int offB = start + 16 * b, offC = start + 16 * c;
                    int shA = 8 - 4 * axis, shB = 8 - 4 * b, shC = 8 - 4 * c;
                    int cellA = rem << shA;
                    for (int jj = 0; jj < 16; jj++)
                    {
                        int bv = Mod(x[offB + jj], p);
                        if (bv == 0) continue;
                        int cellAB = cellA | (jj << shB);
                        for (int kk = 0; kk < 16; kk++)
                        {
                            int cv = Mod(x[offC + kk], p);
                            if (cv == 0) continue;
                            int cell = cellAB | (kk << shC);
                            work[cell] = modP[work[cell] + bv * cv];
                            if (cell < minCell) minCell = cell;
                            if (cell > maxCell) maxCell = cell;
                        }
                    }
                }
                else
                {
                    for (int u = 0; u < image.Length; u++)
                    {
                        int scale = Mod(image[u], p);
                        if (scale == 0) continue;
                        int mode = u % Width / 16;
                        int tOff = start + u / Width * Width;
                        int b = (mode + 1) % 3, c = (mode + 2) % 3;
                        int offB = tOff + 16 * b, offC = tOff + 16 * c;
                        for (int jj = 0; jj < 16; jj++)
                        {
                            int bv = Mod(x[offB + jj], p);
                            if (bv == 0) continue;
                            for (int kk = 0; kk < 16; kk++)
                            {
                                int cv = Mod(x[offC + kk], p);
                                if (cv == 0) continue;
                                int cell = Index47(mode, u % 16, 16 * jj + kk);
                                work[cell] = (byte)((work[cell] + scale * bv * cv) % p);
                                if (cell < minCell) minCell = cell;
                                if (cell > maxCell) maxCell = cell;
                            }
                        }
                    }
                }
                if (minCell > maxCell) continue;

                for (int cur = minCell; cur <= maxCell; cur++)
                {
                    byte f = work[cur];
                    if (f == 0) continue;
                    var pivRow = rowsL[cur];
                    if (pivRow == null)
                    {
                        int r = rk++;
                        pivRankAtCell[cur] = (short)r;
                        pivCol[r] = j;
                        upperU[r * strideU + j] = f;
                        byte sc = inv[f];
                        int nnz = 1;
                        for (int m = cur + 1; m <= maxCell; m++)
                            if (work[m] != 0) nnz++;
                        var packed = new ushort[nnz];
                        packed[0] = (ushort)((cur << 4) | 1);
                        int pos = 1;
                        for (int m = cur + 1; m <= maxCell; m++)
                        {
                            byte wm = work[m];
                            if (wm != 0) packed[pos++] = (ushort)((m << 4) | modP[wm * sc]);
                        }
                        rowsL[cur] = packed;
                        break;
                    }
                    else
                    {
                        int r = pivRankAtCell[cur];
                        upperU[r * strideU + j] = f;
                        int mult = p - f;
                        work[cur] = 0;
                        for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                        {
                            ushort pk = pivRow[rIdx];
                            int colCell = pk >> 4;
                            work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                            if (colCell > maxCell) maxCell = colCell;
                        }
                    }
                }
            }

            if (rk == 0) return false;

            int[] res = FieldResidual(x, p);
            Array.Clear(work, 0, 4096);
            int initErr = 0, rMin = 4096, rMax = -1;
            for (int u = 0; u < 4096; u++)
            {
                int rv = Mod(res[u], p);
                if (rv != 0)
                {
                    work[u] = (byte)rv;
                    initErr++;
                    if (u < rMin) rMin = u;
                    if (u > rMax) rMax = u;
                }
            }
            if (initErr == 0) { linearConsistent = true; solvedErrors = 0; return true; }

            int remNormal = 0;
            for (int cur = rMin; cur <= rMax; cur++)
            {
                byte f = work[cur];
                if (f == 0) continue;
                var pivRow = rowsL[cur];
                if (pivRow == null)
                {
                    remNormal++;
                    continue;
                }
                int r = pivRankAtCell[cur];
                upperU[r * strideU + cols] = f;
                int mult = p - f;
                work[cur] = 0;
                for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                {
                    ushort pk = pivRow[rIdx];
                    int colCell = pk >> 4;
                    work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                    if (colCell > rMax) rMax = colCell;
                }
            }

            linearConsistent = remNormal == 0;
            if (remNormal >= initErr) return false;

            Span<byte> delta = stackalloc byte[cols];
            delta.Clear();
            for (int r = rk - 1; r >= 0; r--)
            {
                int rowOff = r * strideU;
                int rhsVal = upperU[rowOff + cols];
                for (int s = r + 1; s < rk; s++)
                {
                    int pc = pivCol[s];
                    int dv = delta[pc];
                    if (dv != 0) rhsVal += (p - upperU[rowOff + pc]) * dv;
                }
                int pcSelf = pivCol[r];
                delta[pcSelf] = modP[(rhsVal % p) * inv[upperU[rowOff + pcSelf]]];
            }

            int[] cand = x.ToArray();
            for (int j = 0; j < cols; j++)
            {
                int v = delta[j];
                if (v == 0) continue;
                int slot = j / 16, rem = j % 16;
                int start = starts[slot], col = 16 * axes[slot] + rem;
                int[]? image = blocks?[slot]?[col];
                if (image == null) cand[start + col] = (Mod(cand[start + col], p) + v) % p;
                else
                {
                    for (int u = 0; u < image.Length; u++)
                        cand[start + u] = (Mod(cand[start + u], p) + v * Mod(image[u], p)) % p;
                }
            }

            int actualErr = FieldResidual(cand, p).Count(v => v != 0);
            if (actualErr != remNormal)
                throw new InvalidDataException($"Exact window LU replay mismatch ({actualErr} != {remNormal})");
            if (actualErr > 0 && (!HasProducts(cand) || accept?.Invoke(cand) == false))
                return false;

            solvedX = cand;
            solvedErrors = actualErr;
            return true;
        }
    }
}
