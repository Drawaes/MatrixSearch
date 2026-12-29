internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Full 4096 x (48*R) factor-Jacobian first-order solvability check and sparse left-null witness w:
        // when rk([J | T_4 - P]) = rk(J) + 1 over F_p, returns w != 0 satisfying w^T J = 0 and w^T (T_4 - P) = 1 (mod p),
        // certifying that no single-leg-per-product update (even across all R products with no locks) can close P in one pass.
        internal sealed record JacobianWitnessProfile(
            ulong ContentHash,
            int P,
            int RankJ,
            bool Obstructed,
            (int Cell, int Weight)[] Witness,
            int NormalWeight = 0);

        // Multi-witness normal-bundle basis W^T in F_p^{m x 4096} extracted from non-pivot coordinates B^c = {0..4095} \ B
        // of RREF(J(x)^T): satisfies W^T J(x) = 0, W^T (T_4 - P(x)) = (1, ..., 1)^T (mod p), with m <= NormalWeight <= dim coker J(x)
        // linearly independent rows ordered by ascending support weight. Here NormalWeight = h_elim(P) is the Hamming weight of the
        // pivot-reduced elimination remainder (satisfying |I_1(P)| <= d_N(P) <= min(||R_0||_0, h_elim(P)), with h_elim(P) = 0 <=> d_N(P) = 0).
        internal sealed record MultiWitnessProfile(
            ulong ContentHash,
            int P,
            int RankJ,
            int NormalWeight,
            int InvisibleWitnessCount,
            (int Cell, int Weight)[][] Witnesses,
            (int Cell, int Weight)[][]? HomogeneousGuards = null)
        {
            // Keep the sparse rows reusable without pinning every elimination in the witness cache.
            internal WeakReference<HomogeneousQuotient>? Reduction { get; init; }
        }

        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<int[], JacobianWitnessProfile> ArrayWitnessCache = new();
        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<int[], MultiWitnessProfile> ArrayMultiWitnessCache = new();
        private static readonly object WitnessDictLock = new();
        private static readonly Dictionary<ulong, JacobianWitnessProfile> HashWitnessCache = new(256);
        private static readonly Dictionary<ulong, MultiWitnessProfile> HashMultiWitnessCache = new(256);

        internal static JacobianWitnessProfile GetJacobianObstructionWitness(int[] x, int p, int[]? precomputedResidual = null)
        {
            if (p is < 2 or > 15 || x.Length == 0 || x.Length % Width != 0)
                return new(0, p, 0, false, [], 0);
            if (ArrayWitnessCache.TryGetValue(x, out var cached) && cached.P == p)
                return cached;

            ulong hash = 14695981039346656037UL ^ ((ulong)p << 32) ^ (ulong)x.Length;
            for (int i = 0; i < x.Length; i++)
                hash = unchecked((hash ^ (ulong)(uint)Mod(x[i], p)) * 1099511628211UL);

            lock (WitnessDictLock)
            {
                if (HashWitnessCache.TryGetValue(hash, out var byHash) && byHash.P == p)
                {
                    ArrayWitnessCache.AddOrUpdate(x, byHash);
                    return byHash;
                }
            }

            var builtMulti = ComputeMultiWitnessObstructionCore(x, p, hash, maxWitnesses: 24, precomputedResidual);
            var single = builtMulti.NormalWeight == 0 || builtMulti.Witnesses.Length == 0
                ? new JacobianWitnessProfile(hash, p, builtMulti.RankJ, false, [], 0)
                : new JacobianWitnessProfile(hash, p, builtMulti.RankJ, true, builtMulti.Witnesses[0], builtMulti.NormalWeight);

            ArrayWitnessCache.AddOrUpdate(x, single);
            ArrayMultiWitnessCache.AddOrUpdate(x, builtMulti);
            lock (WitnessDictLock)
            {
                if (HashWitnessCache.Count >= 512)
                    HashWitnessCache.Clear();
                if (HashMultiWitnessCache.Count >= 512)
                    HashMultiWitnessCache.Clear();
                HashWitnessCache[hash] = single;
                HashMultiWitnessCache[hash] = builtMulti;
            }
            return single;
        }

        internal static MultiWitnessProfile GetMultiWitnessObstructionBasis(int[] x, int p, int maxWitnesses = 24, int[]? precomputedResidual = null)
        {
            if (p is < 2 or > 15 || x.Length == 0 || x.Length % Width != 0)
                return new(0, p, 0, 0, 0, []);
            int capW = Math.Max(1, maxWitnesses);
            if (ArrayMultiWitnessCache.TryGetValue(x, out var cached) && cached.P == p &&
                (cached.Witnesses.Length >= capW || cached.Witnesses.Length == cached.NormalWeight))
                return cached.Witnesses.Length > capW ? cached with { Witnesses = cached.Witnesses[..capW] } : cached;

            ulong hash = 14695981039346656037UL ^ ((ulong)p << 32) ^ (ulong)x.Length;
            for (int i = 0; i < x.Length; i++)
                hash = unchecked((hash ^ (ulong)(uint)Mod(x[i], p)) * 1099511628211UL);

            lock (WitnessDictLock)
            {
                if (HashMultiWitnessCache.TryGetValue(hash, out var byHash) && byHash.P == p &&
                    (byHash.Witnesses.Length >= capW || byHash.Witnesses.Length == byHash.NormalWeight))
                {
                    ArrayMultiWitnessCache.AddOrUpdate(x, byHash);
                    return byHash.Witnesses.Length > capW ? byHash with { Witnesses = byHash.Witnesses[..capW] } : byHash;
                }
            }

            var built = ComputeMultiWitnessObstructionCore(x, p, hash, Math.Max(24, capW), precomputedResidual);
            ArrayMultiWitnessCache.AddOrUpdate(x, built);
            if (built.Witnesses.Length > 0 || built.NormalWeight == 0)
            {
                var single = built.NormalWeight == 0
                    ? new JacobianWitnessProfile(hash, p, built.RankJ, false, [], 0)
                    : new JacobianWitnessProfile(hash, p, built.RankJ, true, built.Witnesses[0], built.NormalWeight);
                ArrayWitnessCache.AddOrUpdate(x, single);
                lock (WitnessDictLock)
                {
                    if (HashWitnessCache.Count >= 512)
                        HashWitnessCache.Clear();
                    if (HashMultiWitnessCache.Count >= 512)
                        HashMultiWitnessCache.Clear();
                    HashWitnessCache[hash] = single;
                    HashMultiWitnessCache[hash] = built;
                }
            }
            return built.Witnesses.Length > capW ? built with { Witnesses = built.Witnesses[..capW] } : built;
        }

        // Sparse Jacobian rows often have gaps of 256 cells. Skip each zero
        // run while retaining the ascending pivot order used by back substitution.
        private static ushort[] PackJacobianPivot(ReadOnlySpan<byte> row, int start, int scale, ReadOnlySpan<byte> modP)
        {
            var packed = new ushort[row.Length - row.Count((byte)0)];
            int index = 0;
            for (int offset = 0; offset < row.Length;)
            {
                int next = row[offset..].IndexOfAnyExcept((byte)0);
                if (next < 0)
                    break;
                offset += next;
                packed[index++] = (ushort)(((start + offset) << 4) | modP[row[offset] * scale]);
                offset++;
            }
            return packed;
        }

        private static MultiWitnessProfile ComputeMultiWitnessObstructionCore(int[] x, int p, ulong hash, int maxWitnesses, int[]? precomputedResidual) =>
            ComputeMultiWitnessObstructionCore(x, p, hash, maxWitnesses, precomputedResidual, out _);

        private static MultiWitnessProfile ComputeMultiWitnessObstructionCore(int[] x, int p, ulong hash, int maxWitnesses,
            int[]? precomputedResidual, out HomogeneousQuotient? quotient)
        {
            quotient = null;
            int n = x.Length / Width;
            Span<byte> inv = stackalloc byte[16];
            for (int v = 1; v < p; v++)
                inv[v] = (byte)Reciprocal(v, p);
            Span<byte> modP = stackalloc byte[256];
            for (int u = 0; u < 256; u++)
                modP[u] = (byte)(u % p);

            var rows = new ushort[]?[4096];
            byte[] rowTouched = new byte[4096];
            byte[] work = new byte[4096];
            int rkJ = 0;

            for (int t = 0; t < n; t++)
            {
                int baseT = Width * t;
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int offB = baseT + 16 * b, offC = baseT + 16 * c;
                    int shA = 8 - 4 * a, shB = 8 - 4 * b, shC = 8 - 4 * c;
                    for (int i = 0; i < 16; i++)
                    {
                        Array.Clear(work, 0, 4096);
                        int minCell = 4096, maxCell = -1;
                        int cellA = i << shA;
                        for (int j = 0; j < 16; j++)
                        {
                            int bv = Mod(x[offB + j], p);
                            if (bv == 0)
                                continue;
                            int cellAB = cellA | (j << shB);
                            for (int k = 0; k < 16; k++)
                            {
                                int cv = Mod(x[offC + k], p);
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
                                rkJ++;
                                break;
                            }
                            else
                            {
                                int mult = p - f;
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
            }

            int[] res = precomputedResidual ?? FieldResidual(x, p);
            Array.Clear(work, 0, 4096);
            int rMin = 4096, rMax = -1;
            for (int u = 0; u < 4096; u++)
            {
                int rv = Mod(res[u], p);
                if (rv != 0)
                {
                    work[u] = (byte)rv;
                    if (u < rMin)
                        rMin = u;
                    if (u > rMax)
                        rMax = u;
                }
            }
            if (rMin > rMax)
                return new(hash, p, rkJ, 0, 0, []);

            // Reduce T_4 - P(x) across ALL pivot rows of J(x) to extract the complete normal-bundle
            // obstruction vector R_perp in F_p^{4096} / im(J(x)) without halting at the first pivot gap.
            var normalPivots = new List<(int Cell, byte Val, bool IsZeroRow)>(32);
            for (int cur = rMin; cur <= rMax; cur++)
            {
                byte f = work[cur];
                if (f == 0)
                    continue;
                var pivRow = rows[cur];
                if (pivRow == null)
                {
                    normalPivots.Add((cur, f, rowTouched[cur] == 0));
                    continue;
                }
                int mult = p - f;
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

            int normalWeight = normalPivots.Count;
            if (normalWeight == 0)
                return new(hash, p, rkJ, 0, 0, []);

            // Order normal pivots so weight-1 zero-Jacobian-row (invisible) obstructions come first,
            // followed by low-index normal pivots (which have the fewest preceding pivot rows and sparsest back-substitutions).
            normalPivots.Sort((a, b) =>
            {
                int cmp = b.IsZeroRow.CompareTo(a.IsZeroRow);
                return cmp != 0 ? cmp : a.Cell.CompareTo(b.Cell);
            });

            int invCount = 0;
            for (int i = 0; i < normalPivots.Count; i++)
                if (normalPivots[i].IsZeroRow)
                    invCount++;

            int extractCap = Math.Min(normalWeight, Math.Max(maxWitnesses, Math.Min(normalWeight, invCount + 16)));
            int backSubPool = Math.Min(normalWeight, Math.Max(extractCap, Math.Min(40, extractCap + 12)));
            var builtList = new List<(int WeightLen, int Order, (int Cell, int Weight)[] Vec)>(backSubPool);
            byte[] wVec = new byte[4096];

            for (int idx = 0; idx < backSubPool; idx++)
            {
                var (uCell, uVal, isZeroRow) = normalPivots[idx];
                if (isZeroRow)
                {
                    builtList.Add((1, idx, [(uCell, (int)inv[uVal])]));
                    continue;
                }

                Array.Clear(wVec, 0, uCell + 1);
                wVec[uCell] = inv[uVal];
                int wCount = 1;
                for (int k = uCell - 1; k >= 0; k--)
                {
                    var pivRow = rows[k];
                    if (pivRow == null)
                        continue;
                    int dot = 0;
                    for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                    {
                        ushort pk = pivRow[rIdx];
                        int colCell = pk >> 4;
                        if (colCell <= uCell && wVec[colCell] != 0)
                            dot += (pk & 15) * wVec[colCell];
                    }
                    int wk = Mod(-dot, p);
                    if (wk != 0)
                    {
                        wVec[k] = (byte)wk;
                        wCount++;
                    }
                }

                var witness = new (int Cell, int Weight)[wCount];
                int wPos = 0;
                for (int k = 0; k <= uCell; k++)
                    if (wVec[k] != 0)
                        witness[wPos++] = (k, wVec[k]);
                builtList.Add((wCount, idx, witness));
            }

            builtList.Sort((a, b) =>
            {
                int cmp = a.WeightLen.CompareTo(b.WeightLen);
                return cmp != 0 ? cmp : a.Order.CompareTo(b.Order);
            });

            int take = Math.Min(maxWitnesses, builtList.Count);
            var outWitnesses = new (int Cell, int Weight)[take][];
            for (int i = 0; i < take; i++)
                outWitnesses[i] = builtList[i].Vec;

            // Also extract up to 24 sparse homogeneous cokernel guards u in ker(J(x)^T) \cap R_0^\perp
            // (non-pivot cells u in B^c \ supp(r_elim)), prioritizing target monomials and zero-Jacobian-row
            // cells so multi-product quadratic updates avoid exciting new cokernel obstructions in K_0.
            var isInhomNormal = new bool[4096];
            for (int i = 0; i < normalPivots.Count; i++)
                isInhomNormal[normalPivots[i].Cell] = true;

            var homCandidates = new List<(int Tier, int Cell)>(36);
            int tier0Cnt = 0, tier1Cnt = 0, tier2Cnt = 0;
            for (int u = 0; u < 4096; u++)
            {
                if (rows[u] != null || isInhomNormal[u])
                    continue;
                int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                bool isTgt = (u0 & 3) == ((u1 >> 2) & 3) && (u1 & 3) == ((u2 >> 2) & 3) && (u2 & 3) == ((u0 >> 2) & 3);
                if (isTgt && tier0Cnt < 12)
                {
                    homCandidates.Add((0, u));
                    tier0Cnt++;
                }
                else if (rowTouched[u] == 0 && tier1Cnt < 10)
                {
                    homCandidates.Add((1, u));
                    tier1Cnt++;
                }
                else if (rowTouched[u] != 0 && tier2Cnt < 18)
                {
                    homCandidates.Add((2, u));
                    tier2Cnt++;
                }
                if (tier0Cnt >= 12 && tier1Cnt >= 10 && tier2Cnt >= 18)
                    break;
            }

            var homList = new List<(int Tier, int WeightLen, int Order, (int Cell, int Weight)[] Vec)>(homCandidates.Count);
            for (int idx = 0; idx < homCandidates.Count; idx++)
            {
                var (tier, uCell) = homCandidates[idx];
                if (rowTouched[uCell] == 0)
                {
                    homList.Add((tier, 1, idx, [(uCell, 1)]));
                    continue;
                }
                Array.Clear(wVec, 0, uCell + 1);
                wVec[uCell] = 1;
                int wCount = 1;
                for (int k = uCell - 1; k >= 0; k--)
                {
                    var pivRow = rows[k];
                    if (pivRow == null)
                        continue;
                    int dot = 0;
                    for (int rIdx = 1; rIdx < pivRow.Length; rIdx++)
                    {
                        ushort pk = pivRow[rIdx];
                        int colCell = pk >> 4;
                        if (colCell <= uCell && wVec[colCell] != 0)
                            dot += (pk & 15) * wVec[colCell];
                    }
                    int wk = Mod(-dot, p);
                    if (wk != 0)
                    {
                        wVec[k] = (byte)wk;
                        wCount++;
                    }
                }
                var guard = new (int Cell, int Weight)[wCount];
                int gPos = 0;
                for (int k = 0; k <= uCell; k++)
                    if (wVec[k] != 0)
                        guard[gPos++] = (k, wVec[k]);
                homList.Add((tier, wCount, idx, guard));
            }

            homList.Sort((a, b) =>
            {
                int cmp = a.WeightLen.CompareTo(b.WeightLen);
                if (cmp != 0)
                    return cmp;
                cmp = a.Tier.CompareTo(b.Tier);
                return cmp != 0 ? cmp : a.Order.CompareTo(b.Order);
            });
            int takeHom = Math.Min(24, homList.Count);
            var outHomogeneous = new (int Cell, int Weight)[takeHom][];
            for (int i = 0; i < takeHom; i++)
                outHomogeneous[i] = homList[i].Vec;

            quotient = new HomogeneousQuotient(p, rows, work);
            return new(hash, p, rkJ, normalWeight, invCount, outWitnesses, outHomogeneous) { Reduction = new(quotient) };
        }
    }
}
