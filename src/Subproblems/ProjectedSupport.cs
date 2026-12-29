using System.Buffers;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Quotient-projected relaxed bilinear support feasibility result for a set S of (product, fixedAxis) slots:
        // tests whether R_0 in im J(x) + sum_{(t,f) in S} tau_f(L_f(x_t) x F_p^16 x F_p^16) by projecting each mode a
        // modulo U_a = span{L_a(x_t) : (t, a) in S}. When Compatible is false, Separator is an exact original-coordinate
        // witness w in F_p^4096 satisfying w^T J(x) = 0, w^T tau_f(L_f(x_t) x V x V) = 0 for all (t,f) in S, and w^T R_0 = 1.
        internal readonly record struct ProjectedSupportResult(
            bool Compatible,
            int DimensionsRemoved,
            int UnreachableCells,
            int ReducedNormalWeight,
            (int Cell, int Weight)[] Separator);

        internal readonly record struct ProjectionOp(int Axis, int Pivot, int[] NormalizedLeg);

        internal sealed class IncrementalProjectionState : IDisposable
        {
            internal readonly int P;
            internal readonly int N;
            internal readonly int[] ProjectedX;
            internal readonly int[] ProjectedResidual;
            internal readonly List<ProjectionOp> Ops;
            internal readonly ushort[] PivotMasks = new ushort[3];
            private readonly byte[] inv = new byte[16];
            private readonly byte[] modP = new byte[256];

            internal IncrementalProjectionState(ReadOnlySpan<int> baseX, int p, ReadOnlySpan<int> residual)
            {
                P = p;
                N = baseX.Length / Width;
                ProjectedX = ArrayPool<int>.Shared.Rent(baseX.Length);
                ProjectedResidual = ArrayPool<int>.Shared.Rent(4096);
                Ops = new List<ProjectionOp>(16);
                for (int i = 0; i < baseX.Length; i++)
                    ProjectedX[i] = Mod(baseX[i], p);
                for (int u = 0; u < 4096; u++)
                    ProjectedResidual[u] = Mod(residual[u], p);
                for (int v = 1; v < p; v++)
                    inv[v] = (byte)Reciprocal(v, p);
                for (int u = 0; u < 256; u++)
                    modP[u] = (byte)(u % p);
            }

            internal int DimensionsRemoved => Ops.Count;

            public void Dispose()
            {
                ArrayPool<int>.Shared.Return(ProjectedX);
                ArrayPool<int>.Shared.Return(ProjectedResidual);
            }

            // Returns true iff L_fixedAxis(x_prod) is linearly independent of all already-added fixed legs on fixedAxis.
            internal bool HasIndependentFixedLeg(int prod, int fixedAxis)
            {
                int off = Width * prod + 16 * fixedAxis;
                for (int c = 0; c < 16; c++)
                    if (ProjectedX[off + c] != 0)
                        return true;
                return false;
            }

            // Appends slot (prod, fixedAxis) to U_{fixedAxis} and projects both factors and residual in O(R + 256).
            // Returns true iff the slot removed a genuinely new fixed-leg dimension.
            internal bool AddSlot(int prod, int fixedAxis)
            {
                int off = Width * prod + 16 * fixedAxis;
                int pivot = -1;
                for (int c = 0; c < 16; c++)
                {
                    if (ProjectedX[off + c] != 0)
                    {
                        pivot = c;
                        break;
                    }
                }
                if (pivot < 0)
                    return false;

                int scale = inv[ProjectedX[off + pivot]];
                int[] normLeg = new int[16];
                for (int c = 0; c < 16; c++)
                    normLeg[c] = ProjectedX[off + c] * scale % P;

                var op = new ProjectionOp(fixedAxis, pivot, normLeg);
                Ops.Add(op);
                PivotMasks[fixedAxis] |= (ushort)(1 << pivot);

                int xLen = N * Width;
                for (int j = 16 * fixedAxis; j < xLen; j += Width)
                {
                    int pv = ProjectedX[j + pivot];
                    if (pv == 0)
                        continue;
                    int mul = P - pv;
                    for (int k = 0; k < 16; k++)
                        if (normLeg[k] != 0)
                            ProjectedX[j + k] = (ProjectedX[j + k] + mul * normLeg[k]) % P;
                }

                ApplyTensorOp(ProjectedResidual, P, op, transpose: false);
                return true;
            }

            internal ProjectedSupportResult Evaluate(bool reachOnly)
            {
                int unreachable = CountProjectedUnreachable(out int firstUnreachableCell);
                if (unreachable > 0)
                {
                    int rw = inv[ProjectedResidual[firstUnreachableCell]];
                    var sep = PullBackWitness([(firstUnreachableCell, rw)]);
                    return new(false, Ops.Count, unreachable, unreachable, sep);
                }
                if (reachOnly)
                    return new(true, Ops.Count, 0, 0, []);

                int normalWeight = ReduceProjectedJacobian(out var projWitness);
                if (normalWeight == 0 || projWitness.Length == 0)
                    return new(true, Ops.Count, 0, 0, []);

                var fullSep = PullBackWitness(projWitness);
                return new(false, Ops.Count, 0, normalWeight, fullSep);
            }

            private int CountProjectedUnreachable(out int firstCell)
            {
                Span<ulong> masks = stackalloc ulong[Width];
                masks.Clear();
                int xLen = N * Width;
                for (int t = 0, baseT = 0; t < N && baseT < xLen; t++, baseT += Width)
                {
                    ulong bit = 1UL << t;
                    for (int h = 0; h < Width; h++)
                        if (ProjectedX[baseT + h] != 0)
                            masks[h] |= bit;
                }

                int misses = 0;
                firstCell = -1;
                for (int u = 0; u < 4096; u++)
                {
                    if (ProjectedResidual[u] == 0)
                        continue;
                    ulong a = masks[u >> 8];
                    ulong b = masks[16 + ((u >> 4) & 15)];
                    ulong c = masks[32 + (u & 15)];
                    if (((a & b) | (a & c) | (b & c)) == 0)
                    {
                        if (firstCell < 0)
                            firstCell = u;
                        misses++;
                    }
                }
                return misses;
            }

            // Eliminate Pi_S(R_0) against Pi_S(im J(x)), skipping pivot coordinates in PivotMasks[a]
            // where all projected legs and projected residual slices vanish identically.
            private int ReduceProjectedJacobian(out (int Cell, int Weight)[] sparsestProjectedWitness)
            {
                sparsestProjectedWitness = [];
                int rMin = 4096, rMax = -1;
                for (int u = 0; u < 4096; u++)
                {
                    if (ProjectedResidual[u] != 0)
                    {
                        if (u < rMin)
                            rMin = u;
                        rMax = u;
                    }
                }
                if (rMin > rMax)
                    return 0;

                var rows = new ushort[]?[4096];
                byte[] work = ArrayPool<byte>.Shared.Rent(4096);
                byte[] rowTouched = ArrayPool<byte>.Shared.Rent(4096);
                try
                {
                    Array.Clear(rowTouched, 0, 4096);
                    for (int t = 0; t < N; t++)
                    {
                        int baseT = Width * t;
                        for (int a = 0; a < 3; a++)
                        {
                            int b = (a + 1) % 3, c = (a + 2) % 3;
                            int offB = baseT + 16 * b, offC = baseT + 16 * c;
                            int shA = 8 - 4 * a, shB = 8 - 4 * b, shC = 8 - 4 * c;
                            ushort pMaskA = PivotMasks[a];

                            bool hasB = false, hasC = false;
                            for (int j = 0; j < 16; j++)
                            {
                                if (ProjectedX[offB + j] != 0)
                                    hasB = true;
                                if (ProjectedX[offC + j] != 0)
                                    hasC = true;
                            }
                            if (!hasB || !hasC)
                                continue;

                            for (int i = 0; i < 16; i++)
                            {
                                if (((pMaskA >> i) & 1) != 0)
                                    continue;
                                Array.Clear(work, 0, 4096);
                                int minCell = 4096, maxCell = -1;
                                int cellA = i << shA;
                                for (int j = 0; j < 16; j++)
                                {
                                    int bv = ProjectedX[offB + j];
                                    if (bv == 0)
                                        continue;
                                    int cellAB = cellA | (j << shB);
                                    for (int k = 0; k < 16; k++)
                                    {
                                        int cv = ProjectedX[offC + k];
                                        if (cv == 0)
                                            continue;
                                        int cell = cellAB | (k << shC);
                                        rowTouched[cell] = 1;
                                        work[cell] = modP[work[cell] + bv * cv];
                                        if (cell < minCell)
                                            minCell = cell;
                                        if (cell > maxCell)
                                            maxCell = cell;
                                    }
                                }
                                if (minCell > maxCell)
                                    continue;

                                for (int cur = minCell; cur <= maxCell; cur++)
                                {
                                    int next = work.AsSpan(cur, maxCell - cur + 1).IndexOfAnyExcept((byte)0);
                                    if (next < 0)
                                        break;
                                    cur += next;
                                    byte f = work[cur];
                                    var pivRow = rows[cur];
                                    if (pivRow == null)
                                    {
                                        rows[cur] = PackJacobianPivot(work.AsSpan(cur, maxCell - cur + 1), cur, inv[f], modP);
                                        break;
                                    }
                                    int mult = P - f;
                                    work[cur] = 0;
                                    for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                                    {
                                        ushort pk = pivRow[rIdx];
                                        int colCell = pk >> 4;
                                        work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                                        if (colCell > maxCell)
                                            maxCell = colCell;
                                    }
                                }
                            }
                        }
                    }

                    Array.Clear(work, 0, 4096);
                    for (int u = rMin; u <= rMax; u++)
                        work[u] = (byte)ProjectedResidual[u];

                    int normalWeight = 0;
                    int chosenCell = -1;
                    byte chosenVal = 0;
                    bool chosenZeroRow = false;
                    for (int cur = rMin; cur <= rMax; cur++)
                    {
                        byte f = work[cur];
                        if (f == 0)
                            continue;
                        var pivRow = rows[cur];
                        if (pivRow == null)
                        {
                            normalWeight++;
                            bool isZero = rowTouched[cur] == 0;
                            if (chosenCell < 0 || (isZero && !chosenZeroRow))
                            {
                                chosenCell = cur;
                                chosenVal = f;
                                chosenZeroRow = isZero;
                            }
                            continue;
                        }
                        int mult = P - f;
                        work[cur] = 0;
                        for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                        {
                            ushort pk = pivRow[rIdx];
                            int colCell = pk >> 4;
                            work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                            if (colCell > rMax)
                                rMax = colCell;
                        }
                    }

                    if (normalWeight == 0 || chosenCell < 0)
                        return 0;
                    if (chosenZeroRow)
                    {
                        sparsestProjectedWitness = [(chosenCell, inv[chosenVal])];
                        return normalWeight;
                    }

                    Array.Clear(work, 0, chosenCell + 1);
                    work[chosenCell] = inv[chosenVal];
                    int wCount = 1;
                    for (int k = chosenCell - 1; k >= 0; k--)
                    {
                        var pivRow = rows[k];
                        if (pivRow == null)
                            continue;
                        int dot = 0;
                        for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                        {
                            ushort pk = pivRow[rIdx];
                            int colCell = pk >> 4;
                            if (colCell <= chosenCell && work[colCell] != 0)
                                dot += (pk & 15) * work[colCell];
                        }
                        int wk = Mod(-dot, P);
                        if (wk != 0)
                        {
                            work[k] = (byte)wk;
                            wCount++;
                        }
                    }

                    var witness = new (int Cell, int Weight)[wCount];
                    int pos = 0;
                    for (int k = 0; k <= chosenCell; k++)
                        if (work[k] != 0)
                            witness[pos++] = (k, work[k]);
                    sparsestProjectedWitness = witness;
                    return normalWeight;
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(work);
                    ArrayPool<byte>.Shared.Return(rowTouched);
                }
            }

            private (int Cell, int Weight)[] PullBackWitness(ReadOnlySpan<(int Cell, int Weight)> projectedWitness)
            {
                int[] pulled = ArrayPool<int>.Shared.Rent(4096);
                try
                {
                    Array.Clear(pulled, 0, 4096);
                    for (int i = 0; i < projectedWitness.Length; i++)
                    {
                        var (cell, weight) = projectedWitness[i];
                        pulled[cell] = Mod(weight, P);
                    }
                    for (int opIdx = Ops.Count - 1; opIdx >= 0; opIdx--)
                        ApplyTensorOp(pulled, P, Ops[opIdx], transpose: true);

                    int count = 0;
                    for (int u = 0; u < 4096; u++)
                        if (pulled[u] != 0)
                            count++;
                    var result = new (int Cell, int Weight)[count];
                    int pos = 0;
                    for (int u = 0; u < 4096; u++)
                        if (pulled[u] != 0)
                            result[pos++] = (u, pulled[u]);
                    return result;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(pulled);
                }
            }
        }

        private static void ApplyTensorOp(int[] z, int p, ProjectionOp op, bool transpose)
        {
            int a = op.Axis, pivot = op.Pivot;
            int[] l = op.NormalizedLeg;
            int shift = 8 - 4 * a, shB = 8 - 4 * ((a + 1) % 3), shC = 8 - 4 * ((a + 2) % 3);
            for (int b = 0; b < 16; b++)
            {
                int bPart = b << shB;
                for (int c = 0; c < 16; c++)
                {
                    int at = bPart | (c << shC);
                    int pos = at | (pivot << shift);
                    if (!transpose)
                    {
                        int zp = z[pos];
                        if (zp == 0)
                            continue;
                        int mul = p - zp;
                        for (int k = 0; k < 16; k++)
                        {
                            int lk = l[k];
                            if (lk != 0)
                            {
                                int j = at | (k << shift);
                                z[j] = (z[j] + mul * lk) % p;
                            }
                        }
                    }
                    else
                    {
                        int dot = 0;
                        for (int k = 0; k < 16; k++)
                        {
                            int lk = l[k];
                            if (lk != 0)
                                dot += z[at | (k << shift)] * lk;
                        }
                        z[pos] = Mod(z[pos] - dot, p);
                    }
                }
            }
        }

        internal static ProjectedSupportResult TestProjectedNonlinearSupport(
            ReadOnlySpan<int> baseX, int p, ReadOnlySpan<int> residual,
            ReadOnlySpan<(int Prod, int FixedAxis)> slots, bool reachOnly = false)
        {
            if (p is < 2 or > 15 || baseX.Length == 0 || baseX.Length % Width != 0 || residual.Length < 4096)
                return new(false, 0, 0, 0, []);
            using var state = new IncrementalProjectionState(baseX, p, residual);
            for (int i = 0; i < slots.Length; i++)
                state.AddSlot(slots[i].Prod, slots[i].FixedAxis);
            return state.Evaluate(reachOnly);
        }

        // Counts nonzero unlocked entries in the 16x16 mode-fixedAxis contraction matrix
        // C_{prod, fixedAxis}(w)_{j, l} = sum_{i=0..15} L_{fixedAxis}(x_prod)_i * w_{cell(fixedAxis: i, j, l)} (mod p).
        // By Theorem 1(3), if this contraction is identically zero, adding or swapping (prod, fixedAxis)
        // cannot eliminate the separator w even under arbitrary 16x16 two-leg updates and full Jacobian edits.
        internal static int CountUnlockedSeparatorContractions(
            ReadOnlySpan<int> baseX, int p, int prod, int fixedAxis,
            ReadOnlySpan<(int Cell, int Weight)> separator, ReadOnlySpan<bool> lockedCol48)
        {
            if (separator.Length == 0)
                return 0;
            int offF = Width * prod + 16 * fixedAxis;
            int a1 = (fixedAxis + 1) % 3, a2 = (fixedAxis + 2) % 3;
            int shF = 8 - 4 * fixedAxis, sh1 = 8 - 4 * a1, sh2 = 8 - 4 * a2;
            Span<int> mat = stackalloc int[256];
            mat.Clear();
            bool anyTouched = false;
            for (int wi = 0; wi < separator.Length; wi++)
            {
                var (cell, weight) = separator[wi];
                int cf = (cell >> shF) & 15;
                int fv = Mod(baseX[offF + cf], p);
                if (fv == 0)
                    continue;
                int c1 = (cell >> sh1) & 15, c2 = (cell >> sh2) & 15;
                if (lockedCol48.Length >= Width && (lockedCol48[16 * a1 + c1] || lockedCol48[16 * a2 + c2]))
                    continue;
                int idx = (c1 << 4) | c2;
                mat[idx] = (mat[idx] + weight * fv) % p;
                anyTouched = true;
            }
            if (!anyTouched)
                return 0;
            int nnz = 0;
            for (int idx = 0; idx < 256; idx++)
                if (mat[idx] != 0)
                    nnz++;
            return nnz;
        }

        // Exact original-coordinate verifier for a pulled-back projected separator w:
        // checks w^T R_0 != 0 (mod p), w^T J(x) == 0 (mod p), and w^T tau_f(L_f(x_t) x V x V) == 0 (mod p) for all (t, f) in slots.
        internal static bool VerifyProjectedSeparatorCertificate(
            ReadOnlySpan<int> baseX, int p, ReadOnlySpan<int> residual,
            ReadOnlySpan<(int Prod, int FixedAxis)> slots, ReadOnlySpan<(int Cell, int Weight)> separator)
        {
            if (separator.Length == 0 || p < 2 || baseX.Length == 0 || baseX.Length % Width != 0 || residual.Length < 4096)
                return false;
            int n = baseX.Length / Width;
            int dot = 0;
            int[] df = new int[baseX.Length];
            int[] dt = new int[256 * slots.Length];

            for (int wi = 0; wi < separator.Length; wi++)
            {
                var (cell, weight) = separator[wi];
                if ((uint)cell >= 4096)
                    return false;
                int w = Mod(weight, p);
                if (w == 0)
                    continue;
                dot = (dot + Mod(residual[cell], p) * w) % p;
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int i = (cell >> (8 - 4 * a)) & 15;
                    int j = (cell >> (8 - 4 * b)) & 15;
                    int l = (cell >> (8 - 4 * c)) & 15;
                    for (int t = 0; t < n; t++)
                    {
                        int u = t * Width;
                        int bv = Mod(baseX[u + 16 * b + j], p);
                        if (bv == 0)
                            continue;
                        int cv = Mod(baseX[u + 16 * c + l], p);
                        if (cv != 0)
                            df[u + 16 * a + i] = (df[u + 16 * a + i] + w * bv * cv) % p;
                    }
                    for (int s = 0; s < slots.Length; s++)
                    {
                        if (slots[s].FixedAxis != a)
                            continue;
                        int fv = Mod(baseX[slots[s].Prod * Width + 16 * a + i], p);
                        if (fv != 0)
                            dt[s * 256 + (j << 4) + l] = (dt[s * 256 + (j << 4) + l] + w * fv) % p;
                    }
                }
            }
            if (dot % p == 0)
                return false;
            for (int i = 0; i < df.Length; i++)
                if (df[i] % p != 0)
                    return false;
            for (int i = 0; i < dt.Length; i++)
                if (dt[i] % p != 0)
                    return false;
            return true;
        }
    }
}
