using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        // Keep a separate best and a restartable trajectory for every origin.
        public sealed class PrimeLane
        {
            public int P { get; init; }
            public int Rank { get; init; }
            public string Origin { get; init; } = "";
            public int[] Best { get; set; } = [];
            public int[] Current { get; set; } = [];
            public int Errors { get; set; }
            public long Visits { get; set; }
            public long Gains { get; set; }
            public long Restarts { get; set; }
            public long LastGain { get; set; }
            public long Reseeds { get; set; }
            public long LastReseed { get; set; }
            public long SatRequests { get; set; }
            public int OrbitErrors { get; set; }
            public int BasisErrors { get; set; }
            public long Absorptions { get; set; }
            public int PendingBurst { get; set; }
            public double KernelMs { get; set; }
        }

        public List<PrimeLane> PrimeLanes { get; set; } = [];

        internal static int LegColumnPivots(ReadOnlySpan<int> x, int axis, int p, Span<bool> hasCol)
        {
            int n = x.Length / Width;
            int[] a = new int[n * 16];
            for (int t = 0; t < n; t++)
                for (int c = 0; c < 16; c++)
                    a[16 * t + c] = x[Width * t + 16 * axis + c];
            int rk = 0;
            for (int c = 0; c < 16 && rk < n; c++)
            {
                int piv = rk;
                while (piv < n && a[16 * piv + c] == 0) piv++;
                if (piv == n) continue;
                if (piv != rk)
                    for (int j = c; j < 16; j++) (a[16 * rk + j], a[16 * piv + j]) = (a[16 * piv + j], a[16 * rk + j]);
                int inv = Reciprocal(a[16 * rk + c], p);
                for (int j = c; j < 16; j++) a[16 * rk + j] = a[16 * rk + j] * inv % p;
                for (int i = 0; i < n; i++)
                {
                    if (i == rk || a[16 * i + c] == 0) continue;
                    int f = a[16 * i + c];
                    for (int j = c; j < 16; j++) a[16 * i + j] = Mod(a[16 * i + j] - f * a[16 * rk + j], p);
                }
                hasCol[c] = true;
                rk++;
            }
            return rk;
        }

        internal static int LegRank(ReadOnlySpan<int> x, int axis, int p)
        {
            Span<bool> cols = stackalloc bool[16];
            return LegColumnPivots(x, axis, p, cols);
        }

        internal static int[] LegSpans(int[] x, int p) =>
            [LegRank(x, 0, p), LegRank(x, 1, p), LegRank(x, 2, p)];

        internal static int[] PairedRanks(int[] x, int p)
        {
            int n = x.Length / Width;
            int[] ranks = new int[3];
            int[] m = new int[256 * n];
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                Array.Clear(m);
                for (int t = 0; t < n; t++)
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[Width * t + 16 * b + j];
                        if (bj == 0) continue;
                        for (int k = 0; k < 16; k++)
                            m[(16 * j + k) * n + t] = bj * x[Width * t + 16 * c + k] % p;
                    }
                int rk = 0;
                for (int col = 0; col < n && rk < 256; col++)
                {
                    int piv = rk;
                    while (piv < 256 && m[piv * n + col] == 0) piv++;
                    if (piv == 256) continue;
                    if (piv != rk)
                        for (int j = col; j < n; j++) (m[rk * n + j], m[piv * n + j]) = (m[piv * n + j], m[rk * n + j]);
                    int inv = Reciprocal(m[rk * n + col], p);
                    for (int j = col; j < n; j++) m[rk * n + j] = m[rk * n + j] * inv % p;
                    for (int i = 0; i < 256; i++)
                    {
                        if (i == rk || m[i * n + col] == 0) continue;
                        int f = m[i * n + col];
                        for (int j = col; j < n; j++) m[i * n + j] = Mod(m[i * n + j] - f * m[rk * n + j], p);
                    }
                    rk++;
                }
                ranks[a] = rk;
            }
            return ranks;
        }

        internal static bool FullStructure(int[] x, int p)
        {
            if (x.Length < 40 * Width || x.Length % Width != 0 || !HasProducts(x)) return false;
            int n = x.Length / Width;
            if (LegRank(x, 0, p) != 16 || LegRank(x, 1, p) != 16 || LegRank(x, 2, p) != 16) return false;
            var paired = PairedRanks(x, p);
            return paired[0] == n && paired[1] == n && paired[2] == n;
        }

        // Exact paired-column absorption + residual coordinate-fibre refill.
        // Dependent paired columns L_r^{(b)} \otimes L_r^{(c)} are absorbed into
        // the independent pivot products' third leg with zero tensor change;
        // if the residual already lies in the reduced paired span, solve for an
        // exact lower-rank closure immediately, otherwise refill freed slots
        // with independent residual fibres and restore any missing leg dimension.
        internal static (int[] X, int Errors, int Absorbed) AbsorbAndRefill(int[] x, int p)
        {
            int n = x.Length / Width;
            int[] y = x.ToArray();
            int totalAbsorbed = 0;
            int stride = n + 16;
            int[] rref = new int[256 * stride];
            int[] pivCols = new int[n], activeSlots = new int[n], bPiv = new int[n];
            bool[] isPiv = new bool[n], rowIsPiv = new bool[n];
            int[] basis = new int[n * 256];
            Span<int> tmpPair = stackalloc int[256];
            Span<int> rowBuf = stackalloc int[256];
            Span<bool> hasA = stackalloc bool[16], hasB = stackalloc bool[16], hasC = stackalloc bool[16];

            bool InsertPair(ReadOnlySpan<int> pairVec, Span<int> buf, ref int bCount, bool commit)
            {
                pairVec.CopyTo(buf);
                for (int q = 0; q < bCount; q++)
                {
                    int pc = bPiv[q], f = buf[pc];
                    if (f == 0) continue;
                    int bOff = q * 256;
                    for (int j = pc; j < 256; j++) buf[j] = Mod(buf[j] - f * basis[bOff + j], p);
                }
                int np = -1;
                for (int j = 0; j < 256; j++) if (buf[j] != 0) { np = j; break; }
                if (np < 0) return false;
                if (commit)
                {
                    int inv = Reciprocal(buf[np], p);
                    int bOff = bCount * 256;
                    Array.Clear(basis, bOff, 256);
                    for (int j = np; j < 256; j++) basis[bOff + j] = buf[j] * inv % p;
                    bPiv[bCount++] = np;
                }
                return true;
            }

            for (int pass = 0; pass < 6; pass++)
            {
                bool anyChanged = false;
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    Array.Clear(rref);
                    Array.Clear(isPiv);
                    for (int t = 0; t < n; t++)
                        for (int j = 0; j < 16; j++)
                        {
                            int bj = y[Width * t + 16 * b + j];
                            if (bj == 0) continue;
                            for (int k = 0; k < 16; k++)
                                rref[(16 * j + k) * stride + t] = bj * y[Width * t + 16 * c + k] % p;
                        }

                    int rk = 0;
                    for (int col = 0; col < n && rk < 256; col++)
                    {
                        int piv = rk;
                        while (piv < 256 && rref[piv * stride + col] == 0) piv++;
                        if (piv == 256) continue;
                        if (piv != rk)
                            for (int j = col; j < n; j++) (rref[rk * stride + j], rref[piv * stride + j]) = (rref[piv * stride + j], rref[rk * stride + j]);
                        int inv = Reciprocal(rref[rk * stride + col], p);
                        for (int j = col; j < n; j++) rref[rk * stride + j] = rref[rk * stride + j] * inv % p;
                        for (int i = 0; i < 256; i++)
                        {
                            if (i == rk || rref[i * stride + col] == 0) continue;
                            int f = rref[i * stride + col];
                            for (int j = col; j < n; j++) rref[i * stride + j] = Mod(rref[i * stride + j] - f * rref[rk * stride + j], p);
                        }
                        pivCols[rk] = col;
                        isPiv[col] = true;
                        rk++;
                    }
                    if (rk == n) continue;

                    int[] res = FieldResidual(y, p);
                    int beforeErr = res.Count(v => v != 0);
                    if (beforeErr == 0) return (y, 0, totalAbsorbed);

                    for (int r = 0; r < n; r++)
                    {
                        if (isPiv[r]) continue;
                        for (int idx = 0; idx < rk; idx++)
                        {
                            int alpha = rref[idx * stride + r];
                            if (alpha == 0) continue;
                            int s = pivCols[idx];
                            for (int h = 0; h < 16; h++)
                                y[Width * s + 16 * a + h] = (y[Width * s + 16 * a + h] + alpha * y[Width * r + 16 * a + h]) % p;
                        }
                        Array.Clear(y, Width * r, Width);
                        totalAbsorbed++;
                    }
                    for (int idx = 0; idx < rk; idx++)
                    {
                        int s = pivCols[idx];
                        if (!y.AsSpan(Width * s + 16 * a, 16).ContainsAnyExcept(0))
                        {
                            Array.Clear(y, Width * s, Width);
                            isPiv[s] = false;
                            totalAbsorbed++;
                        }
                    }

                    res = FieldResidual(y, p);
                    if (res.Count(v => v != 0) != beforeErr)
                        throw new InvalidDataException("Paired absorption mismatch");

                    int activeCount = 0;
                    for (int s = 0; s < n; s++) if (isPiv[s]) activeSlots[activeCount++] = s;

                    // Check if the reduced activeCount < n paired span already solves T_4 exactly!
                    if (activeCount > 0)
                    {
                        int augCols = activeCount + 16;
                        Array.Clear(rref);
                        for (int idx = 0; idx < activeCount; idx++)
                        {
                            int s = activeSlots[idx];
                            for (int j = 0; j < 16; j++)
                                for (int k = 0; k < 16; k++)
                                    rref[(16 * j + k) * stride + idx] = y[Width * s + 16 * b + j] * y[Width * s + 16 * c + k] % p;
                        }
                        for (int pair = 0; pair < 256; pair++)
                            for (int i = 0; i < 16; i++)
                                rref[pair * stride + activeCount + i] = res[Index47(a, i, pair)];

                        int ark = 0;
                        bool inconsistent = false;
                        for (int col = 0; col < augCols && ark < 256; col++)
                        {
                            int piv = ark;
                            while (piv < 256 && rref[piv * stride + col] == 0) piv++;
                            if (piv == 256) continue;
                            if (col >= activeCount) { inconsistent = true; break; }
                            if (piv != ark)
                                for (int j = col; j < augCols; j++) (rref[ark * stride + j], rref[piv * stride + j]) = (rref[piv * stride + j], rref[ark * stride + j]);
                            int inv = Reciprocal(rref[ark * stride + col], p);
                            for (int j = col; j < augCols; j++) rref[ark * stride + j] = rref[ark * stride + j] * inv % p;
                            for (int i = 0; i < 256; i++)
                            {
                                if (i == ark || rref[i * stride + col] == 0) continue;
                                int f = rref[i * stride + col];
                                for (int j = col; j < augCols; j++) rref[i * stride + j] = Mod(rref[i * stride + j] - f * rref[ark * stride + j], p);
                            }
                            ark++;
                        }
                        if (!inconsistent && ark == activeCount)
                        {
                            for (int idx = 0; idx < activeCount; idx++)
                            {
                                int s = activeSlots[idx];
                                for (int i = 0; i < 16; i++)
                                    y[Width * s + 16 * a + i] = (y[Width * s + 16 * a + i] + rref[idx * stride + activeCount + i]) % p;
                            }
                            if (FieldResidual(y, p).All(v => v == 0)) return (y, 0, totalAbsorbed);
                        }
                    }

                    int bCount = 0;
                    for (int idx = 0; idx < activeCount; idx++)
                    {
                        int s = activeSlots[idx];
                        for (int j = 0; j < 16; j++)
                            for (int k = 0; k < 16; k++)
                                tmpPair[16 * j + k] = y[Width * s + 16 * b + j] * y[Width * s + 16 * c + k] % p;
                        InsertPair(tmpPair, rowBuf, ref bCount, commit: true);
                    }
                    hasB.Clear();
                    hasC.Clear();
                    LegColumnPivots(y, b, p, hasB);
                    LegColumnPivots(y, c, p, hasC);

                    for (int r = 0; r < n; r++)
                    {
                        if (isPiv[r]) continue;
                        int bestPair = -1, bestScore = int.MinValue, bestGain = 0;
                        for (int pair = 0; pair < 256; pair++)
                        {
                            int gain = 0;
                            for (int i = 0; i < 16; i++)
                                if (res[Index47(a, i, pair)] != 0) gain++;
                            int missBonus = (!hasB[pair / 16] ? 1 : 0) + (!hasC[pair % 16] ? 1 : 0);
                            int score = gain > 0 ? 1024 * missBonus + gain : -100 + missBonus;
                            if (score <= bestScore) continue;
                            tmpPair.Clear();
                            tmpPair[pair] = 1;
                            if (!InsertPair(tmpPair, rowBuf, ref bCount, commit: false)) continue;
                            bestScore = score;
                            bestPair = pair;
                            bestGain = gain;
                        }
                        if (bestPair >= 0)
                        {
                            tmpPair.Clear();
                            tmpPair[bestPair] = 1;
                            InsertPair(tmpPair, rowBuf, ref bCount, commit: true);
                            int j0 = bestPair / 16, k0 = bestPair % 16;
                            hasB[j0] = true;
                            hasC[k0] = true;
                            y[Width * r + 16 * b + j0] = 1;
                            y[Width * r + 16 * c + k0] = 1;
                            if (bestGain > 0)
                            {
                                for (int i = 0; i < 16; i++)
                                {
                                    int id = Index47(a, i, bestPair);
                                    y[Width * r + 16 * a + i] = res[id];
                                    res[id] = 0;
                                }
                            }
                            else
                            {
                                y[Width * r + 16 * a + (r % 16)] = 1;
                            }
                            anyChanged = true;
                        }
                    }
                }

                for (int a = 0; a < 3; a++)
                {
                    hasA.Clear();
                    int spanRk = LegColumnPivots(y, a, p, hasA);
                    if (spanRk == 16) continue;
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int[] order = Enumerable.Range(0, n).OrderByDescending(t =>
                        y.AsSpan(Width * t + 16 * b, 16).ToArray().Count(v => v != 0) *
                        y.AsSpan(Width * t + 16 * c, 16).ToArray().Count(v => v != 0)).ToArray();
                    // Find spanRk pivot rows of (L^{(a)})^T in priority order so spare rows take missing coordinates.
                    int[] tr = new int[16 * n];
                    for (int i = 0; i < 16; i++)
                        for (int idx = 0; idx < n; idx++)
                            tr[i * n + idx] = y[Width * order[idx] + 16 * a + i];
                    Array.Clear(rowIsPiv);
                    int rrk = 0;
                    for (int col = 0; col < n && rrk < 16; col++)
                    {
                        int piv = rrk;
                        while (piv < 16 && tr[piv * n + col] == 0) piv++;
                        if (piv == 16) continue;
                        if (piv != rrk)
                            for (int j = col; j < n; j++) (tr[rrk * n + j], tr[piv * n + j]) = (tr[piv * n + j], tr[rrk * n + j]);
                        int inv = Reciprocal(tr[rrk * n + col], p);
                        for (int j = col; j < n; j++) tr[rrk * n + j] = tr[rrk * n + j] * inv % p;
                        for (int i = 0; i < 16; i++)
                        {
                            if (i == rrk || tr[i * n + col] == 0) continue;
                            int f = tr[i * n + col];
                            for (int j = col; j < n; j++) tr[i * n + j] = Mod(tr[i * n + j] - f * tr[rrk * n + j], p);
                        }
                        rowIsPiv[order[col]] = true;
                        rrk++;
                    }
                    int[] res = FieldResidual(y, p);
                    int freeCursor = n - 1;
                    for (int col = 0; col < 16; col++)
                    {
                        if (hasA[col]) continue;
                        while (freeCursor >= 0 && rowIsPiv[order[freeCursor]]) freeCursor--;
                        if (freeCursor < 0) break;
                        int t = order[freeCursor--];
                        int bestVal = 1, bestDelta = int.MaxValue;
                        for (int val = 1; val < p; val++)
                        {
                            int deltaErr = 0;
                            for (int j = 0; j < 16; j++)
                            {
                                int bj = y[Width * t + 16 * b + j];
                                if (bj == 0) continue;
                                for (int k = 0; k < 16; k++)
                                {
                                    int prod = val * bj * y[Width * t + 16 * c + k] % p;
                                    if (prod == 0) continue;
                                    int cur = res[Index47(a, col, 16 * j + k)];
                                    if (cur == 0) deltaErr++;
                                    else if (cur == prod) deltaErr--;
                                }
                            }
                            if (deltaErr < bestDelta) { bestDelta = deltaErr; bestVal = val; }
                        }
                        int h = Width * t + 16 * a + col;
                        y[h] = (y[h] + bestVal) % p;
                        for (int j = 0; j < 16; j++)
                        {
                            int bj = y[Width * t + 16 * b + j];
                            if (bj == 0) continue;
                            for (int k = 0; k < 16; k++)
                            {
                                int prod = bestVal * bj * y[Width * t + 16 * c + k] % p;
                                if (prod == 0) continue;
                                int id = Index47(a, col, 16 * j + k);
                                res[id] = Mod(res[id] - prod, p);
                            }
                        }
                        anyChanged = true;
                    }
                }
                if (!anyChanged) break;
            }
            if (!HasProducts(y))
            {
                for (int t = 0; t < n; t++)
                    for (int a = 0; a < 3; a++)
                        if (!y.AsSpan(Width * t + 16 * a, 16).ContainsAnyExcept(0))
                            y[Width * t + 16 * a + (t % 16)] = 1;
            }
            return (y, FieldResidual(y, p).Count(v => v != 0), totalAbsorbed);
        }

        // Compress an orbit residual using a linked row and inverse
        // column shear. Score the sparse tensor first and replay the full
        // factors after each accepted move. This is a change of basis only.
        internal static (int[] X, int Errors) SparseOrbit(int[] x, int p, int initial, int maxSteps = 64)
        {
            if (initial is < 1 or > 4096 || maxSteps < 1 || x.Length % Width != 0 || x.Length / Width is < 40 or > 47 ||
                x.Any(v => v < 0 || v >= p) || !HasProducts(x))
                throw new InvalidDataException("Invalid orbit start");
            int[] residual = FieldResidual(x, p);
            if (residual.Count(v => v != 0) != initial) throw new InvalidDataException("Orbit error mismatch");
            int errors = initial;
            var delta = new int[4096];
            var changed = new int[3 * initial];
            for (int step = 0; step < maxSteps && errors > 1; step++)
            {
                var ids = Enumerable.Range(0, 4096).Where(i => residual[i] != 0).ToArray();
                int best = errors;
                (int Axis, int I, int J, int Scale) move = default;
                for (int a = 0; a < 3; a++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) if (i != j)
                            for (int v = 1; v < p; v++)
                            {
                                int row = 10 - 4 * a, col = 8 - 4 * ((a + 2) % 3);
                                int count = 0;
                                foreach (int id in ids)
                                {
                                    bool left = ((id >> row) & 3) == j, right = ((id >> col) & 3) == i;
                                    int u = (i - j) << row, w = (j - i) << col;
                                    if (left) { changed[count++] = id + u; delta[id + u] += v * residual[id]; }
                                    if (right) { changed[count++] = id + w; delta[id + w] -= v * residual[id]; }
                                    if (left && right) { changed[count++] = id + u + w; delta[id + u + w] -= v * v * residual[id]; }
                                }
                                int score = errors;
                                for (int k = 0; k < count; k++)
                                {
                                    int h = changed[k];
                                    if (delta[h] == 0) continue;
                                    if (residual[h] == 0) score++;
                                    if ((residual[h] + delta[h]) % p == 0) score--;
                                    delta[h] = 0;
                                }
                                if (score >= best) continue;
                                best = score;
                                move = (a, i, j, v);
                            }
                if (best == errors) break;
                var y = x.ToArray();
                for (int t = 0; t < x.Length; t += Width)
                    for (int k = 0; k < 4; k++)
                    {
                        int row = t + 16 * move.Axis + k, col = t + 16 * ((move.Axis + 2) % 3) + 4 * k;
                        y[row + 4 * move.I] = Mod(x[row + 4 * move.I] + move.Scale * x[row + 4 * move.J], p);
                        y[col + move.J] = Mod(x[col + move.J] - move.Scale * x[col + move.I], p);
                    }
                x = y;
                residual = FieldResidual(x, p);
                if (residual.Count(v => v != 0) != best) throw new InvalidDataException("Orbit basis replay");
                errors = best;
            }
            return (x, errors);
        }

        private void AddPrime(int p, string name, int[] x, int errors)
        {
            int rank = x.Length / Width;
            if (rank is < 40 or > 47 || rank * Width != x.Length || !HasProducts(x) ||
                x.Any(v => v < 0 || v >= p) || FieldResidual(x, p).Count(v => v != 0) != errors)
                throw new InvalidDataException($"Invalid prime start {name} mod {p}");
            var lane = PrimeLanes.Find(l => l.P == p && l.Rank == rank && l.Origin == name);
            if (lane == null)
            {
                lane = new() { P = p, Rank = rank, Origin = name, Errors = 4097 };
                PrimeLanes.Add(lane);
            }
            if (lane.Best.Length > 0 && FullStructure(lane.Best, p) && !FullStructure(x, p)) return;
            if (errors >= lane.Errors) return;
            lane.Current = lane.Best = x;
            lane.Errors = errors;
            lane.LastGain = lane.Visits;
            if (name.StartsWith("loop/", StringComparison.Ordinal) || name.StartsWith("tied/", StringComparison.Ordinal))
                lane.PendingBurst = 6;
        }

        internal void InitializePrimes()
        {
            InitializeIndependent();
            if (PrimeLanes.Any(l => l.Origin == "allgpu")) return;
            foreach (int p in new[] { 7, 11, 13 })
                foreach (string name in new[] { "allgpu", "sparse", "groups/D4", "groups/S3xC2", "groups/A4" })
                {
                    using var file = File.OpenRead($"fixtures/field/{name}/p{p}.json");
                    using var doc = JsonDocument.Parse(file);
                    var row = doc.RootElement;
                    int[] x = row.GetProperty("factors").Deserialize<int[]>()!;
                    if (row.GetProperty("prime").GetInt32() != p || x.Length != 47 * Width)
                        throw new InvalidDataException("Incompatible prime controls");
                    AddPrime(p, name, x, row.GetProperty("errors").GetInt32());
                    var y = x[..(46 * Width)];
                    AddPrime(p, name, y, FieldResidual(y, p).Count(v => v != 0));
                }
        }

        internal static (int[] X, int Errors, float Ms) ModeStep(int[] x, int p, int axis, int seed, int trials)
        {
            var (y, errors, ms, _) = ModeStep(x, p, axis, seed, trials, absorb: true);
            return (y, errors, ms);
        }

        // Solve one mode against all sixteen fibres. Allow unconstrained
        // zero-error hits to collapse rank directly; otherwise select a
        // 16-dimensional column transversal on axis and absorb any paired
        // column dependencies into residual-cancelling refills.
        internal static (int[] X, int Errors, float Ms, int Absorbed) ModeStep(int[] x, int p, int axis, int seed, int trials, bool absorb)
        {
            int rank = x.Length / Width;
            var offsets = new int[rank + 1];
            var terms = new int[256 * rank];
            var rhs = new byte[4096];
            var residual = FieldResidual(x, p);
            int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
            for (int t = 0, k = 0; t < rank; t++)
            {
                for (int h = 0; h < 256; h++)
                {
                    int v = x[t * Width + b + h / 16] * x[t * Width + c + h % 16] % p;
                    if (v != 0) terms[k++] = (h << 8) | (v << 4) | Reciprocal(v, p);
                }
                offsets[t + 1] = k;
            }
            Span<int> origFibreScore = stackalloc int[16];
            for (int i = 0; i < 16; i++)
                for (int h = 0; h < 256; h++)
                {
                    byte rv = (byte)residual[Index47(axis, i, h)];
                    rhs[i * 256 + h] = rv;
                    if (rv != 0) origFibreScore[i]++;
                }
            var delta = new byte[trials * 16 * rank];
            var scores = new int[trials * 16];
            float ms;
            fixed (int* start = offsets, nz = terms, costs = scores)
            fixed (byte* target = rhs, d = delta)
            {
                int rc = MatrixMath.FieldKernels.FieldModes(p, 256, rank, 16, trials, 2, (uint)seed, start, nz, target, d, costs, out ms);
                if (rc != 0) throw new InvalidOperationException($"CUDA field mode failed ({rc})");
            }

            // Unconstrained check: allow exact zero-error collapses through untouched.
            int unconstrainedTotal = 0;
            Span<int> rawBest = stackalloc int[16];
            for (int i = 0; i < 16; i++)
            {
                int best = i;
                for (int j = i + 16; j < scores.Length; j += 16)
                    if (scores[j] < scores[best]) best = j;
                rawBest[i] = best;
                unconstrainedTotal += scores[best];
            }
            if (unconstrainedTotal == 0)
            {
                int[] yExact = x.ToArray();
                for (int i = 0; i < 16; i++)
                    for (int t = 0; t < rank; t++)
                    {
                        int j = Width * t + 16 * axis + i;
                        yExact[j] = (x[j] + delta[rank * rawBest[i] + t]) % p;
                    }
                if (FieldResidual(yExact, p).Any(v => v != 0))
                    throw new InvalidDataException("Field mode exact replay");
                return (yExact, 0, ms, 0);
            }

            bool NonZeroTrial(int fibre, int tr)
            {
                if (tr < 0)
                {
                    for (int t = 0; t < rank; t++)
                        if (x[Width * t + 16 * axis + fibre] != 0) return true;
                    return false;
                }
                int off = rank * (tr * 16 + fibre);
                for (int t = 0; t < rank; t++)
                    if ((x[Width * t + 16 * axis + fibre] + delta[off + t]) % p != 0) return true;
                return false;
            }

            // Fast path: pick the lowest-error non-zero column per fibre.
            int[] y = x.ToArray();
            for (int i = 0; i < 16; i++)
            {
                int bestTr = -2, bestSc = int.MaxValue;
                if (NonZeroTrial(i, -1)) { bestTr = -1; bestSc = origFibreScore[i]; }
                for (int tr = 0; tr < trials; tr++)
                {
                    int sc = scores[tr * 16 + i];
                    if (sc < bestSc && NonZeroTrial(i, tr)) { bestSc = sc; bestTr = tr; }
                }
                if (bestTr >= 0)
                {
                    int off = rank * (bestTr * 16 + i);
                    for (int t = 0; t < rank; t++)
                        y[Width * t + 16 * axis + i] = (x[Width * t + 16 * axis + i] + delta[off + t]) % p;
                }
            }

            // If any fibre dependencies occurred, select a 16-dimensional column transversal.
            if (LegRank(y, axis, p) < 16)
            {
                var lists = new (int Score, int Trial)[16][];
                for (int i = 0; i < 16; i++)
                {
                    var items = new List<(int Score, int Trial)>(trials + 1);
                    if (NonZeroTrial(i, -1)) items.Add((origFibreScore[i], -1));
                    for (int tr = 0; tr < trials; tr++)
                        if (NonZeroTrial(i, tr)) items.Add((scores[tr * 16 + i], tr));
                    items.Sort((u, v) => u.Score.CompareTo(v.Score));
                    lists[i] = [.. items];
                }
                int[] fibreOrder = Enumerable.Range(0, 16)
                    .OrderBy(i => lists[i].Length > 0 ? lists[i][0].Score : 9999).ToArray();
                int[] basis = new int[16 * rank];
                int[] pivCol = new int[16];
                int basisCount = 0;
                Span<int> colVec = stackalloc int[rank];
                Span<int> work = stackalloc int[rank];

                void WriteColumn(int fibre, int tr, Span<int> dest)
                {
                    if (tr < 0)
                    {
                        for (int t = 0; t < rank; t++) dest[t] = x[Width * t + 16 * axis + fibre];
                        return;
                    }
                    int off = rank * (tr * 16 + fibre);
                    for (int t = 0; t < rank; t++)
                        dest[t] = (x[Width * t + 16 * axis + fibre] + delta[off + t]) % p;
                }

                bool TryInsert(ReadOnlySpan<int> vec, Span<int> row)
                {
                    vec.CopyTo(row);
                    for (int r = 0; r < basisCount; r++)
                    {
                        int pc = pivCol[r], f = row[pc];
                        if (f == 0) continue;
                        int bOff = r * rank;
                        for (int j = pc; j < rank; j++) row[j] = Mod(row[j] - f * basis[bOff + j], p);
                    }
                    int np = -1;
                    for (int j = 0; j < rank; j++) if (row[j] != 0) { np = j; break; }
                    if (np < 0) return false;
                    int inv = Reciprocal(row[np], p);
                    int dst = basisCount * rank;
                    Array.Clear(basis, dst, rank);
                    for (int j = np; j < rank; j++) basis[dst + j] = row[j] * inv % p;
                    pivCol[basisCount++] = np;
                    return true;
                }

                foreach (int i in fibreOrder)
                {
                    bool placed = false;
                    foreach (var cand in lists[i])
                    {
                        WriteColumn(i, cand.Trial, colVec);
                        if (TryInsert(colVec, work))
                        {
                            for (int t = 0; t < rank; t++) y[Width * t + 16 * axis + i] = colVec[t];
                            placed = true;
                            break;
                        }
                    }
                    if (!placed)
                    {
                        if (lists[i].Length > 0) WriteColumn(i, lists[i][0].Trial, colVec);
                        else colVec.Clear();
                        for (int t = 0; t < rank; t++)
                        {
                            int old = colVec[t];
                            colVec[t] = (old + 1) % p;
                            if (TryInsert(colVec, work))
                            {
                                for (int r = 0; r < rank; r++) y[Width * r + 16 * axis + i] = colVec[r];
                                break;
                            }
                            colVec[t] = old;
                        }
                    }
                }
            }

            // Changing an all-zero row of a rank-16 R x 16 matrix preserves rank 16.
            if (!HasProducts(y))
            {
                for (int t = 0; t < rank; t++)
                {
                    int off = Width * t + 16 * axis;
                    if (!y.AsSpan(off, 16).ContainsAnyExcept(0))
                    {
                        if (x.AsSpan(off, 16).ContainsAnyExcept(0)) x.AsSpan(off, 16).CopyTo(y.AsSpan(off, 16));
                        else y[off + (t % 16)] = 1;
                    }
                }
            }

            if (!absorb)
                return (y, FieldResidual(y, p).Count(v => v != 0), ms, 0);
            var (clean, actual, absorbed) = AbsorbAndRefill(y, p);
            return (clean, actual, ms, absorbed);
        }

        internal (int[]? Hit, double Ms, double Reward) PrimeStep(int rank, int seed, int trials = 512)
        {
            var lane = ChoosePrime(rank);
            rank = lane.Rank;
            int p = lane.P;
            long visit = lane.Visits++;
            int[] x = lane.Current;
            bool burst = lane.PendingBurst > 0;
            if (burst)
            {
                lane.PendingBurst--;
            }
            else
            {
                bool fresh = visit - Math.Max(lane.LastGain, lane.LastReseed) >= 48;
                if (fresh)
                {
                    lane.Reseeds++;
                    lane.LastReseed = visit;
                    x = TraceStart(rank, p, new Random(seed), lane.Reseeds % 4 != 0);
                }
                else if (visit % 6 == 0 && visit - lane.LastReseed >= 12) x = lane.Best;
                if (visit % 6 == 3 && visit - lane.LastReseed >= 12)
                {
                    x = lane.Best.ToArray();
                    var rng = new Random(seed);
                    for (int j = 0; j < 1 + visit / 6 % 4; j++)
                    {
                        int i = rng.Next(x.Length);
                        x[i] = (x[i] + rng.Next(1, p)) % p;
                    }
                    if (!HasProducts(x)) x = lane.Best;
                    lane.Restarts++;
                }
            }
            var (y, errors, ms, absorbed) = ModeStep(x, p, (int)((visit + visit / 6) % 3), seed, trials, absorb: true);
            lane.Absorptions += absorbed;
            if (errors > 0 && burst && lane.PendingBurst == 0 && errors <= 192)
                (y, errors) = SparseOrbit(y, p, errors, maxSteps: 16);
            lane.Current = y;
            lane.KernelMs += ms;
            if (errors == 0) { lane.Current = lane.Best; return (Lift(CompactHit(y), p, 48), ms, 4); }
            bool healCollapsed = lane.Best.Length > 0 && !FullStructure(lane.Best, p);
            if (!healCollapsed && errors >= lane.Errors) return (null, ms, 0);
            double reward = healCollapsed || errors >= lane.Errors ? 0 : Math.Log((lane.Errors + 1.0) / (errors + 1));
            lane.Best = y;
            lane.Errors = errors;
            lane.Gains++;
            lane.LastGain = lane.Visits;
            if (p == 7 && rank >= 46 && errors <= 64)
            {
                Defect.Protect(lane.Origin, y, errors);
                Defect.Seed(y, p);
            }
            return (null, ms, reward);
        }
    }
}
