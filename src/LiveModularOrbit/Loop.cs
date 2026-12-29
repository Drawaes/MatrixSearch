using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveModularOrbit
    {
        public sealed class LoopLane
        {
            public int P { get; set; }
            public int Rank { get; set; }
            public string Name { get; set; } = "";
            public int[] Sectors { get; set; } = [];
            public int[] Current { get; set; } = [];
            public int[] TrajBest { get; set; } = [];
            public int[] Best { get; set; } = [];
            public int Errors { get; set; } = 4097;
            public int TrajErrors { get; set; } = 4097;
            public int CurrentErrors { get; set; } = 4097;
            public int TensorErrors { get; set; } = 4097;
            public int MinTensor { get; set; } = 4097;
            public int[] TensorBest { get; set; } = [];
            public int[] TensorBestZ { get; set; } = [];
            public int[] TensorBestSectors { get; set; } = [];
            public int TensorBestLoop { get; set; } = 4097;
            public int FeasibleMinTensor { get; set; } = 4097;
            public int[] FeasibleTensorBest { get; set; } = [];
            public int[] FeasibleTensorBestZ { get; set; } = [];
            public int[] FeasibleTensorBestSectors { get; set; } = [];
            public int FeasibleTensorBestLoop { get; set; } = 4097;
            public int SpanMinTensor { get; set; } = 4097;
            public long Visits { get; set; }
            public int LocalStall { get; set; }
            public int TrajStall { get; set; }
            public long Gains { get; set; }
            public long LoopSatGains { get; set; }
            public long TensorSatGains { get; set; }
            public long Escapes { get; set; }
            public long Restarts { get; set; }
            public long Warm { get; set; }
            public double Ms { get; set; }
            public long TrajectoryStart { get; set; }
            public int[] BestZ { get; set; } = [];
            public int[] BestSectors { get; set; } = [];
            public long Revisits { get; set; }
            internal LoopPlan? Plan;
            // All coefficient arrays are replaced, never mutated in place.
            internal LoopLane Snapshot() => (LoopLane)MemberwiseClone();
        }

        // Each rank-one leg is a pair of four-vectors. A signed
        // stabilizer adds a second pair, with its sign on the left.
        // The 64 columns of each mode form a square cross-flattening.
        internal sealed partial class LoopPlan
        {
            private readonly Field field;
            private readonly int[][][] group;
            private readonly int p, factorCount;
            private readonly int[] owner = new int[64], first = new int[64], size = new int[64];
            private readonly int[][,] maps;
            private readonly int[] ids;
            private readonly int[] starts;
            private readonly int[][][][] eigen;

            internal LoopPlan(string name, int prime, int[] sectors)
            {
                p = prime;
                field = Tables(name, p);
                group = Vertices(name, Library.Value);
                ids = sectors;
                starts = new int[ids.Length];
                eigen = new int[ids.Length][][][];
                maps = Enumerable.Range(0, 6).Select(_ => new int[64, 4]).ToArray();
                int col = 0;
                for (int b = 0; b < ids.Length; b++)
                {
                    starts[b] = col;
                    var sector = field.Types[ids[b] % 16];
                    factorCount += sector.Size * Width;
                    int h = Array.FindIndex(sector.Signs, 1, s => s >= 0);
                    int d = h < 0 ? 1 : 2;
                    if (ids[b] >= 16)
                    {
                        int mask = sector.Signs[h], sign = ids[b] >= 32 ? -1 : 1;
                        eigen[b] = [Eigen(group[h][0], sign), Eigen(group[h][1], (mask & 1) == 0 ? sign : -sign),
                            Eigen(group[h][2], (mask & 4) == 0 ? sign : -sign)];
                    }
                    foreach (int rep in sector.Reps)
                    {
                        int begin = col;
                        for (int j = 0; j < d; j++, col++)
                        {
                            owner[col] = b;
                            first[col] = begin;
                            size[col] = d;
                            for (int a = 0; a < 6; a++)
                            {
                                int v = (a / 2 + a % 2) % 3;
                                int[] g = group[rep][v];
                                if (j == 1 && eigen[b] == null)
                                    g = ComposeActions(g, group[h][v]);
                                int sign = j == 1 && eigen[b] == null && a % 2 == 0 && (sector.Signs[h] & (1 << (a / 2))) != 0 ? -1 : 1;
                                for (int k = 0; k < 4; k++)
                                    maps[a][col, k] = sign * g[k];
                            }
                        }
                    }
                }
                if (col != 64)
                    throw new InvalidDataException("Expected saturated matrix rank sum");
            }

            [InlineArray(4)]
            private struct Column
            {
                private int first;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static int Dot(in Column a, in Column b) =>
                a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];

            private Column Vector(int[] z, int layer, int i)
            {
                Column v = default;
                if (eigen[owner[i]] is { } spaces)
                {
                    int off = 24 * owner[i] + 4 * layer + 2 * (i - first[i]);
                    int[][] basis = spaces[(layer / 2 + layer % 2) % 3];
                    for (int k = 0; k < 4; k++)
                    {
                        int m = maps[layer][i, k];
                        v[Math.Abs(m) - 1] = Mod(Math.Sign(m) * (z[off] * basis[0][k] + z[off + 1] * basis[1][k]), p);
                    }
                    return v;
                }
                for (int k = 0; k < 4; k++)
                {
                    int m = maps[layer][i, k];
                    v[Math.Abs(m) - 1] = Mod(Math.Sign(m) * z[24 * owner[i] + 4 * layer + k], p);
                }
                return v;
            }

            // Construct dual columns at each vertex. For rank two solve
            // R^T L=1 and R^T gL=0. Since g is a signed permutation and
            // g^2 is scalar, the transformed columns are dual as well.
            private void Dual(int[] z, int b, Random rng)
            {
                int i = starts[b], d = size[i];
                for (int vertex = 0; vertex < 3; vertex++)
                {
                    int layer = vertex * 2, left = 24 * b + 4 * layer, right = 24 * b + 4 * ((layer + 5) % 6);
                    if (eigen[b] is { } spaces)
                    {
                        PureDual(z, left, right, spaces[vertex], rng);
                        continue;
                    }
                    Array.Clear(z, right, 4);
                    for (int trial = 0; ; trial++)
                    {
                        if (trial == 128)
                            throw new InvalidDataException("No dual column");
                        Array.Clear(z, left, 4);
                        z[left + rng.Next(4)] = 1;
                        if (trial >= 3)
                            z[left + rng.Next(4)] = rng.Next(1, p);
                        var u = Vector(z, layer, i);
                        if (d == 1)
                        {
                            z[right + ((ReadOnlySpan<int>)u).IndexOf(1)] = 1;
                            break;
                        }
                        var v = Vector(z, layer, i + 1);
                        bool found = false;
                        for (int j = 0; j < 4 && !found; j++)
                            for (int k = j + 1; k < 4 && !found; k++)
                            {
                                int det = Mod(u[j] * v[k] - u[k] * v[j], p);
                                if (det == 0)
                                    continue;
                                z[right + j] = Mod(v[k] * field.Inv[det], p);
                                z[right + k] = Mod(-v[j] * field.Inv[det], p);
                                found = true;
                            }
                        if (found)
                            break;
                    }
                }
            }

            // Recover a representative L R^T (or L R^T + g(L R^T))
            // from an actual Sixteenths product. Solve for R from one
            // or two independent rows and verify all sixteen entries.
            private bool Factor(int[] z, int b, int term, int mode)
            {
                int t = starts[b], d = size[t], layer = 2 * mode, offset = 24 * b + 4 * layer;
                int[] a = Array.ConvertAll(Library.Value.Sixteenths[(48 * term + 16 * mode)..(48 * term + 16 * mode + 16)],
                    x => Mod(x * Reciprocal(16 % p, p), p));
                for (int c = 0; c < 16; c++)
                {
                    for (int j = 0; j < 4; j++)
                        z[offset + j] = (a[4 * j + c % 4] + (c / 4) * a[4 * j + (c + 1) % 4]) % p;
                    Column u = Vector(z, layer, t), v = d == 2 ? Vector(z, layer, t + 1) : default;
                    bool found = false;
                    for (int i = 0; i < 4 && !found; i++)
                        for (int j = i; j < 4 && !found; j++)
                        {
                            int det = d == 1 ? u[i] : Mod(u[i] * v[j] - u[j] * v[i], p);
                            if (det == 0)
                                continue;
                            for (int k = 0; k < 4; k++)
                            {
                                int val = d == 1 ? a[4 * i + k] : a[4 * i + k] * v[j] - a[4 * j + k] * v[i];
                                z[offset + 4 + k] = Mod(val * Reciprocal(det, p), p);
                            }
                            found = true;
                        }
                    if (!found)
                        continue;
                    Column r = Vector(z, layer + 1, t), s = d == 2 ? Vector(z, layer + 1, t + 1) : default;
                    int h = 0;
                    while (h < 16 && (u[h / 4] * r[h % 4] + v[h / 4] * s[h % 4]) % p == a[h])
                        h++;
                    if (h == 16)
                        return true;
                }
                return false;
            }

            internal bool SameOwner(int i, int j) => owner[i] == owner[j];
            internal int BlockSize(int i) => size[i];
            internal int[] ColumnVector(int[] z, int layer, int i) => [.. Vector(z, layer, i)];

            private int StructuralPenalty(int[] z, int[] x, bool checkPaired = true)
            {
                ExpandInto(z, x);
                int n = x.Length / Width;
                int spanDeficit = (16 - LiveState.LegRank(x, 0, p)) +
                    (16 - LiveState.LegRank(x, 1, p)) +
                    (16 - LiveState.LegRank(x, 2, p));
                if (!checkPaired)
                    return 64 * spanDeficit;
                var pr = LiveState.PairedRanks(x, p);
                int pairDeficit = (n - pr[0]) + (n - pr[1]) + (n - pr[2]);
                return 64 * spanDeficit + 16 * pairDeficit;
            }

            internal bool FullLegSpans(int[] z)
            {
                int[] x = Expand(z);
                return LiveState.LegRank(x, 0, p) == 16 &&
                    LiveState.LegRank(x, 1, p) == 16 &&
                    LiveState.LegRank(x, 2, p) == 16;
            }

            internal bool FullLoopFeasible(int[] z) => LiveState.FullFeasible(Expand(z), p);

            internal int[] Draw(Random rng, out int warm, bool useSeed = true)
            {
                var z = new int[24 * ids.Length];
                warm = 0;
                var seen = new HashSet<string>();
                bool[] wasMatched = new bool[ids.Length];
                for (int b = 0; b < ids.Length; b++)
                {
                    int[] terms = Enumerable.Range(0, 48).ToArray();
                    rng.Shuffle(terms);
                    bool matched = false;
                    foreach (int term in terms)
                    {
                        if (!useSeed || eigen[b] != null)
                            break;
                        if (!Factor(z, b, term, 0) || !Factor(z, b, term, 1) || !Factor(z, b, term, 2))
                            continue;
                        if (!seen.Add(OrbitKey(z, b)))
                            continue;
                        matched = true;
                        wasMatched[b] = true;
                        warm++;
                        break;
                    }
                    if (!matched)
                    {
                        for (int dup = 0; ; dup++)
                        {
                            if (dup == 128)
                                throw new InvalidDataException("Cannot sample a distinct orbit");
                            Dual(z, b, rng);
                            if (seen.Add(OrbitKey(z, b)))
                                break;
                        }
                    }
                }
                if (!useSeed && warm == 0 && !FullLoopFeasible(z))
                {
                    var expanded = new int[factorCount];
                    int bestPen = StructuralPenalty(z, expanded);
                    int[] candidate = (int[])z.Clone();
                    for (int retry = 0; retry < 6 && bestPen > 0; retry++)
                    {
                        for (int b = 0; b < ids.Length; b++)
                            if (!wasMatched[b])
                                Dual(candidate, b, rng);
                        int pen = StructuralPenalty(candidate, expanded);
                        if (pen < bestPen)
                        {
                            bestPen = pen;
                            z = (int[])candidate.Clone();
                        }
                    }
                }
                return z;
            }

            private int BlockLength(int b) => field.Types[ids[b] % 16].Size * Width;

            private string OrbitKey(int[] z, int b)
            {
                Span<int> block = stackalloc int[BlockLength(b)];
                ExpandBlock(z, b, block);
                var bytes = new byte[block.Length];
                for (int h = 0; h < block.Length; h++)
                    bytes[h] = (byte)block[h];
                return Convert.ToBase64String(LiveDefect.CanonicalProducts(bytes, p));
            }

            private void ExpandBlock(int[] z, int b, Span<int> x)
            {
                int i = starts[b];
                for (int t = 0; t < x.Length; t += Width)
                {
                    int d = size[i];
                    for (int a = 0; a < 3; a++)
                    {
                        var left = Vector(z, 2 * a, i);
                        var right = Vector(z, 2 * a + 1, i);
                        var otherLeft = d == 2 ? Vector(z, 2 * a, i + 1) : default;
                        var otherRight = d == 2 ? Vector(z, 2 * a + 1, i + 1) : default;
                        var leg = x.Slice(t + 16 * a, 16);
                        for (int h = 0; h < 16; h++)
                            leg[h] = (left[h / 4] * right[h % 4] + otherLeft[h / 4] * otherRight[h % 4]) % p;
                    }
                    i += d;
                }
            }

            internal int[] Expand(int[] z)
            {
                var x = new int[factorCount];
                ExpandInto(z, x);
                return x;
            }

            private void ExpandInto(int[] z, int[] x)
            {
                int offset = 0;
                for (int b = 0; b < ids.Length; b++)
                {
                    int length = BlockLength(b);
                    ExpandBlock(z, b, x.AsSpan(offset, length));
                    offset += length;
                }
            }

            // R_i^T V_j W_i L_j, with i,j indexing individual columns
            // of the U factors. One scalar layer is linear across all
            // representatives. An exact solution must give I_64.
            internal int[] Matrix(int[] z)
            {
                var result = new int[4096];
                FillMatrix(z, result);
                return result;
            }

            private void FillMatrix(int[] z, Span<int> result)
            {
                Span<Column> f = stackalloc Column[6 * 64];
                for (int a = 0; a < 6; a++)
                    for (int i = 0; i < 64; i++)
                        f[64 * a + i] = Vector(z, a, i);

                // Each block has at most two columns. Accumulate in 64 bits
                // so the three dot products need only one modular reduction.
                for (int i = 0; i < 64; i++)
                    for (int j = 0; j < 64; j++)
                    {
                        long value = 0;
                        for (int k = first[j]; k < first[j] + size[j]; k++)
                        {
                            int left = Dot(f[64 + i], f[128 + k]);
                            if (left == 0)
                                continue;
                            for (int m = first[i]; m < first[i] + size[i]; m++)
                                value += (long)left * Dot(f[192 + k], f[256 + m]) * Dot(f[320 + m], f[j]);
                        }
                        result[64 * i + j] = (int)(value % p);
                    }
            }

            private static int Target(int h) => h % 65 == 0 ? 1 : 0;

            private static int CountErrors(ReadOnlySpan<int> matrix)
            {
                int count = 0;
                for (int h = 0; h < matrix.Length; h++)
                    if (matrix[h] != Target(h))
                        count++;
                return count;
            }

            internal int Errors(int[] z) => CountErrors(Matrix(z));

            private int Errors(int[] z, Span<int> matrix)
            {
                FillMatrix(z, matrix);
                return CountErrors(matrix);
            }

            // At fixed rank sum 64 an exact endpoint has every diagonal
            // block equal to I_d. Preserve these identities exactly. They
            // force all three matrix ranks to remain d, since every map
            // in R_i^T V_i W_i L_i must have rank at least d.
            private void CheckDiagonal(ReadOnlySpan<int> value)
            {
                for (int i = 0; i < 64; i++)
                    for (int j = first[i]; j < first[i] + size[i]; j++)
                        if (value[64 * i + j] != Target(64 * i + j))
                            throw new InvalidDataException("Diagonal loop lost");
            }

            // The other images have conjugate self-contractions. Use
            // only the first product of each representative for the
            // local nullspace and check all images after the solve.
            private int Kernel(ReadOnlySpan<Column> columns, int i, Span<Column> directions)
            {
                Span<Column> pivots = stackalloc Column[4];
                pivots.Clear();
                for (int r = i; r < i + size[i]; r++)
                    for (int c = i; c < i + size[i]; c++)
                    {
                        var row = columns[64 * r + c];
                        for (int j = 0; j < 4; j++)
                        {
                            int v = row[j];
                            if (v == 0)
                                continue;
                            ref var pivot = ref pivots[j];
                            if (pivot[j] == 0)
                            {
                                for (int k = j; k < 4; k++)
                                    pivot[k] = row[k] * field.Inv[v] % p;
                                break;
                            }
                            for (int k = j; k < 4; k++)
                                row[k] = Mod(row[k] - v * pivot[k], p);
                        }
                    }
                int count = 0;
                for (int j = 0; j < 4; j++)
                    if (pivots[j][j] == 0)
                    {
                        Column v = default;
                        v[j] = 1;
                        for (int k = j - 1; k >= 0; k--)
                            if (pivots[k][k] != 0)
                                for (int h = k + 1; h < 4; h++)
                                    v[k] = Mod(v[k] - pivots[k][h] * v[h], p);
                        directions[count++] = v;
                    }
                return count;
            }

            // Compute only the d_b x d_b diagonal block of orbit b.
            private void DiagonalBlock(int[] z, int b, Span<int> block)
            {
                int i0 = starts[b], d = size[i0];
                Span<Column> f = stackalloc Column[6 * 2];
                for (int a = 0; a < 6; a++)
                    for (int q = 0; q < d; q++)
                        f[2 * a + q] = Vector(z, a, i0 + q);
                for (int r = 0; r < d; r++)
                    for (int c = 0; c < d; c++)
                    {
                        long val = 0;
                        for (int k = 0; k < d; k++)
                            for (int m = 0; m < d; m++)
                                val += (long)Dot(f[2 + r], f[4 + k]) * Dot(f[6 + k], f[8 + m]) * Dot(f[10 + m], f[c]);
                        block[r * d + c] = (int)(val % p);
                    }
            }

            // Guided 4D (left, right) Grassmannian tunnel + 3-vertex de-cloning:
            // break singular 2x2 orbit-clone minors (M_{ij} M_{ji} == 1) by
            // re-dualizing all three vertices of cloned orbits simultaneously,
            // and sample rank-preserving single-vertex re-dualizations while
            // preferring full (16, 16, 16) leg spans.
            internal int[] Escape(int[] z, Random rng)
            {
                int[] mat = Matrix(z);
                Span<int> bad = stackalloc int[ids.Length];
                Span<int> badErr = stackalloc int[ids.Length];
                Span<bool> cloned = stackalloc bool[ids.Length];
                int badCount = 0;
                var canonSeen = new HashSet<string>();
                for (int b = 0; b < ids.Length; b++)
                {
                    bool dupOrbit = !canonSeen.Add(OrbitKey(z, b));
                    int i0 = starts[b], d = size[i0], err = 0, cloneHits = 0;
                    for (int q = 0; q < d; q++)
                    {
                        int rIdx = i0 + q;
                        for (int c = 0; c < 64; c++)
                        {
                            int rc = mat[64 * rIdx + c], cr = mat[64 * c + rIdx];
                            if (rc != Target(64 * rIdx + c))
                                err++;
                            if (cr != Target(64 * c + rIdx))
                                err++;
                            if ((c < i0 || c >= i0 + d) && rc != 0 && rc * cr % p == 1)
                                cloneHits++;
                        }
                    }
                    cloned[b] = dupOrbit || cloneHits > 0;
                    if (err > 0 || dupOrbit)
                    {
                        int weight = err + (cloned[b] ? 256 : 0);
                        int pos = badCount++;
                        while (pos > 0 && badErr[pos - 1] < weight)
                        {
                            bad[pos] = bad[pos - 1];
                            badErr[pos] = badErr[pos - 1];
                            pos--;
                        }
                        bad[pos] = b;
                        badErr[pos] = weight;
                    }
                }
                if (badCount == 0)
                    return z;

                int[] best = z;
                int bestComposite = int.MaxValue;
                int[] trial = new int[z.Length];
                var expanded = new int[factorCount];
                Span<int> diag = stackalloc int[4];
                Span<int> sys = stackalloc int[4 * 5];
                Span<int> pivCol = stackalloc int[4];
                Span<int> sol = stackalloc int[4];
                Span<bool> isPiv = stackalloc bool[4];

                for (int sample = 0; sample < 16; sample++)
                {
                    int b = sample % 3 != 2 ? bad[sample % Math.Min(badCount, 2)] : bad[rng.Next(badCount)];
                    // Full 3-vertex de-cloning whenever orbit b is cloned (and on 4 periodic samples)
                    // so untouched vertices cannot pull the orbit straight back onto the clone.
                    if ((cloned[b] && sample < 8) || sample is 12 or 15)
                    {
                        Array.Copy(z, trial, z.Length);
                        Dual(trial, b, rng);
                        if (!trial.AsSpan(24 * b, 24).SequenceEqual(z.AsSpan(24 * b, 24)))
                        {
                            int composite = Errors(trial, mat) + StructuralPenalty(trial, expanded, checkPaired: sample < 2);
                            if (composite < bestComposite)
                            {
                                bestComposite = composite;
                                best = (int[])trial.Clone();
                            }
                        }
                        continue;
                    }

                    int i0 = starts[b], d = size[i0], eqs = d * d;
                    int vertex = (sample + rng.Next(3)) % 3;
                    int left = 24 * b + 8 * vertex, right = 24 * b + 4 * ((2 * vertex + 5) % 6);
                    Array.Copy(z, trial, z.Length);
                    bool built = false;
                    for (int attempt = 0; attempt < 16; attempt++)
                    {
                        Array.Copy(z, 24 * b, trial, 24 * b, 24);
                        for (int k = 0; k < 4; k++)
                            trial[left + k] = attempt < 6
                                ? (trial[left + k] + (rng.Next(2) == 0 ? rng.Next(p) : 0)) % p
                                : rng.Next(p);
                        if (trial.AsSpan(left, 4).IndexOfAnyExcept(0) < 0)
                            continue;

                        sys.Clear();
                        for (int k = 0; k < 4; k++)
                        {
                            Array.Clear(trial, right, 4);
                            trial[right + k] = 1;
                            DiagonalBlock(trial, b, diag);
                            for (int r = 0; r < eqs; r++)
                                sys[r * 5 + k] = diag[r];
                        }
                        for (int r = 0; r < d; r++)
                            sys[(r * d + r) * 5 + 4] = 1;

                        int rk = 0;
                        pivCol.Fill(-1);
                        for (int col = 0; col < 4 && rk < eqs; col++)
                        {
                            int piv = rk;
                            while (piv < eqs && sys[piv * 5 + col] == 0)
                                piv++;
                            if (piv == eqs)
                                continue;
                            int inv = field.Inv[sys[piv * 5 + col]];
                            for (int c = col; c <= 4; c++)
                            {
                                int tmp = sys[piv * 5 + c];
                                sys[piv * 5 + c] = sys[rk * 5 + c];
                                sys[rk * 5 + c] = tmp * inv % p;
                            }
                            for (int r = 0; r < eqs; r++)
                            {
                                if (r == rk || sys[r * 5 + col] == 0)
                                    continue;
                                int factor = sys[r * 5 + col];
                                for (int c = col; c <= 4; c++)
                                    sys[r * 5 + c] = Mod(sys[r * 5 + c] - factor * sys[rk * 5 + c], p);
                            }
                            pivCol[rk++] = col;
                        }
                        bool consistent = true;
                        for (int r = rk; r < eqs; r++)
                            if (sys[r * 5 + 4] != 0)
                            {
                                consistent = false;
                                break;
                            }
                        if (!consistent)
                            continue;

                        sol.Clear();
                        isPiv.Clear();
                        for (int r = 0; r < rk; r++)
                            isPiv[pivCol[r]] = true;
                        for (int c = 0; c < 4; c++)
                            if (!isPiv[c])
                                sol[c] = rng.Next(p);
                        for (int r = 0; r < rk; r++)
                        {
                            int val = sys[r * 5 + 4];
                            for (int c = pivCol[r] + 1; c < 4; c++)
                                if (!isPiv[c])
                                    val = Mod(val - sys[r * 5 + c] * sol[c], p);
                            sol[pivCol[r]] = val;
                        }
                        for (int k = 0; k < 4; k++)
                            trial[right + k] = sol[k];
                        if (trial.AsSpan(24 * b, 24).SequenceEqual(z.AsSpan(24 * b, 24)))
                            continue;
                        DiagonalBlock(trial, b, diag);
                        bool ok = true;
                        for (int r = 0; r < d; r++)
                            for (int c = 0; c < d; c++)
                                if (diag[r * d + c] != (r == c ? 1 : 0))
                                    ok = false;
                        if (ok)
                        {
                            built = true;
                            break;
                        }
                    }
                    if (!built)
                        continue;
                    int score = Errors(trial, mat) + StructuralPenalty(trial, expanded, checkPaired: sample < 2);
                    if (score < bestComposite)
                    {
                        bestComposite = score;
                        best = (int[])trial.Clone();
                    }
                }
                FillMatrix(best, mat);
                CheckDiagonal(mat);
                return best;
            }

            // Within a single layer every cell of BA belongs to exactly one orbit,
            // and G-equivariance replicates the representative d_b rows/columns
            // across all cosets. Exhaustively evaluate F_p^{dim ker} (<= 49..2197
            // points) per orbit while penalizing singular 2x2 orbit-clone minors
            // (1 - M_{ij} M_{ji} == 0 mod p) without ever increasing loop errors.
            internal (int[] Z, int Errors) Solve(int[] z, int layer, Random rng)
            {
                // Keep scratch local to this solve. The same immutable plan can
                // also serve concurrent verification and coupled repair calls.
                var value = ArrayPool<int>.Shared.Rent(4096);
                var columns = ArrayPool<Column>.Shared.Rent(4096);
                try
                {
                    return SolveLayer(z, layer, rng, value.AsSpan(0, 4096), columns.AsSpan(0, 4096));
                }
                finally
                {
                    ArrayPool<Column>.Shared.Return(columns);
                    ArrayPool<int>.Shared.Return(value);
                }
            }

            private (int[] Z, int Errors) SolveLayer(int[] z, int layer, Random rng, Span<int> value, Span<Column> columns)
            {
                var y = z.ToArray();
                for (int k = 0; k < 4; k++)
                {
                    for (int b = 0; b < ids.Length; b++)
                        for (int j = 0; j < 4; j++)
                            y[b * 24 + 4 * layer + j] = j == k ? 1 : 0;
                    FillMatrix(y, value);
                    for (int h = 0; h < value.Length; h++)
                        columns[h][k] = value[h];
                }
                z.CopyTo(y, 0);
                FillMatrix(z, value);
                CheckDiagonal(value);
                bool byRow = layer is 1 or 4 or 5;
                Span<Column> dirs = stackalloc Column[4];
                int expectedTotal = 0;
                Span<byte> baseRem = stackalloc byte[128], oppositeInverse = stackalloc byte[128];
                Span<byte> d0 = stackalloc byte[128], d1 = stackalloc byte[128], d2 = stackalloc byte[128];
                Span<byte> cur2 = stackalloc byte[128], cur1 = stackalloc byte[128], cur0 = stackalloc byte[128];

                for (int b = 0; b < ids.Length; b++)
                {
                    int i0 = starts[b], end = b + 1 < ids.Length ? starts[b + 1] : 64;
                    int d = size[i0], reps = (end - i0) / d, mCells = 64 * d;
                    int kb = Kernel(columns, i0, dirs);

                    int zeroErr = 0, zeroClones = 0;
                    for (int m = 0; m < mCells; m++)
                    {
                        int idx = i0 + m / 64, other = m % 64;
                        int h = byRow ? 64 * idx + other : 64 * other + idx;
                        int hOpp = byRow ? 64 * other + idx : 64 * idx + other;
                        byte rem = (byte)Mod(value[h] - Target(h), p);
                        baseRem[m] = rem;
                        // A nonzero entry and its reciprocal give a singular
                        // 2x2 minor. Cache the inverse for all trials in this orbit.
                        oppositeInverse[m] = (byte)((other < i0 || other >= end) ? field.Inv[value[hOpp]] : 0);
                        if (rem != 0)
                        {
                            zeroErr++;
                            if (rem == oppositeInverse[m])
                                zeroClones++;
                        }
                        if (kb >= 1)
                            d0[m] = (byte)(Dot(columns[h], dirs[0]) % p);
                        if (kb >= 2)
                            d1[m] = (byte)(Dot(columns[h], dirs[1]) % p);
                        if (kb >= 3)
                            d2[m] = (byte)(Dot(columns[h], dirs[2]) % p);
                    }

                    // Never disturb an orbit block whose rows/columns already match I_64.
                    if (kb == 0 || zeroErr == 0)
                    {
                        expectedTotal += zeroErr * reps;
                        continue;
                    }

                    int bestErr = zeroErr, bestCost = zeroErr + 2 * zeroClones;
                    int best0 = 0, best1 = 0, best2 = 0;
                    int strictTies = 0;
                    int lim2 = kb >= 3 ? p : 1, lim1 = kb >= 2 ? p : 1;

                    for (int c2 = 0; c2 < lim2; c2++)
                    {
                        if (c2 == 0)
                            baseRem[..mCells].CopyTo(cur2);
                        else
                            for (int m = 0; m < mCells; m++)
                            {
                                int v = cur2[m] + d2[m];
                                cur2[m] = (byte)(v >= p ? v - p : v);
                            }

                        for (int c1 = 0; c1 < lim1; c1++)
                        {
                            if (c1 == 0)
                                cur2[..mCells].CopyTo(cur1);
                            else
                                for (int m = 0; m < mCells; m++)
                                {
                                    int v = cur1[m] + d1[m];
                                    cur1[m] = (byte)(v >= p ? v - p : v);
                                }

                            for (int c0 = 0; c0 < p; c0++)
                            {
                                int err = 0, clones = 0;
                                if (c0 == 0)
                                {
                                    for (int m = 0; m < mCells; m++)
                                    {
                                        byte v = cur1[m];
                                        cur0[m] = v;
                                        if (v != 0)
                                        {
                                            err++;
                                            if (v == oppositeInverse[m])
                                                clones++;
                                        }
                                    }
                                }
                                else
                                {
                                    for (int m = 0; m < mCells; m++)
                                    {
                                        int v = cur0[m] + d0[m];
                                        if (v >= p)
                                            v -= p;
                                        cur0[m] = (byte)v;
                                        if (v != 0)
                                        {
                                            err++;
                                            if (v == oppositeInverse[m])
                                                clones++;
                                        }
                                    }
                                }

                                if ((c0 | c1 | c2) == 0 || err > zeroErr)
                                    continue;
                                int cost = err + 2 * clones;
                                if (cost < bestCost || (cost == bestCost && err < bestErr))
                                {
                                    bestCost = cost;
                                    bestErr = err;
                                    best0 = c0;
                                    best1 = c1;
                                    best2 = c2;
                                    strictTies = 1;
                                }
                                else if (cost == bestCost && err == bestErr &&
                                    (err < zeroErr || clones < zeroClones) && rng.Next(++strictTies) == 0)
                                {
                                    best0 = c0;
                                    best1 = c1;
                                    best2 = c2;
                                }
                            }
                        }
                    }

                    expectedTotal += bestErr * reps;
                    int offset = 24 * b + 4 * layer;
                    if (best0 != 0)
                        for (int k = 0; k < 4; k++)
                            y[offset + k] = (y[offset + k] + best0 * dirs[0][k]) % p;
                    if (best1 != 0)
                        for (int k = 0; k < 4; k++)
                            y[offset + k] = (y[offset + k] + best1 * dirs[1][k]) % p;
                    if (best2 != 0)
                        for (int k = 0; k < 4; k++)
                            y[offset + k] = (y[offset + k] + best2 * dirs[2][k]) % p;
                }

                FillMatrix(y, value);
                CheckDiagonal(value);
                int actual = CountErrors(value);
                if (actual != expectedTotal)
                    throw new InvalidDataException("Factored loop replay");
                return (y, actual);
            }
        }

        internal static int[] Layout(string name, int rank, Random rng, bool useSeed = true, long restart = 0)
        {
            int order = int.Parse(name[1..]);
            int free = (2 * rank - 64) / order, paired = 2 * (64 - rank) / order;
            if (free * order + paired * order / 2 != rank)
                throw new InvalidDataException("Loop rank");
            int maxSector = order == 4 ? 4 : 8;
            // Sixteenths has four stabilized sector-1 orbits under H4,
            // two each of sectors 1 and 6 under H8, and one each under H16.
            // Start with target-compatible Pauli sectors {1, 6} on the first
            // seeded layout, then stratify across all stabilizer sectors.
            int[] seedPrefix = !useSeed ? [] : order switch
            {
                4 => [1, 1, 1, 1],
                8 => [1, 6, 1, 6],
                _ => [1, 6],
            };
            var chosen = new int[paired];
            int prefix = Math.Min(paired, seedPrefix.Length);
            Array.Copy(seedPrefix, chosen, prefix);
            if (useSeed && restart == 0)
            {
                int[] pauli = order == 4 ? [1] : [1, 6];
                for (int i = prefix; i < paired; i++)
                    chosen[i] = pauli[(i - prefix + rng.Next(pauli.Length)) % pauli.Length];
            }
            else
            {
                int[] bag = Enumerable.Range(1, maxSector).ToArray();
                for (int i = prefix; i < paired; i++)
                {
                    int slot = (i - prefix) % bag.Length;
                    if (slot == 0)
                        rng.Shuffle(bag);
                    chosen[i] = bag[slot];
                }
            }
            // Pure-eigenspace rank-two orbits have zero single-layer kernel
            // dimension under saturation; keep them on occasional cold restarts
            // so warm trajectories retain full two-dimensional rank-two kernels.
            if (!useSeed && paired > 0 && restart % 12 is 5 or 8)
                chosen[0] += restart % 12 == 5 ? 16 : 32;
            return [.. new int[free], .. chosen];
        }
    }

    internal sealed partial class LiveState
    {
        public List<LiveModularOrbit.LoopLane> Loops { get; set; } = [];
        public long LoopVisits { get; set; }
        internal void InitializeLoops()
        {
            var tiedSpecs = Skip47
                ? new[] { ("A4", 45), ("H8", 44), ("SkewS3", 42), ("H8", 40), ("H4", 40) }
                : new[] { ("A4", 45), ("SkewS3", 42) };
            foreach (int p in new[] { 7, 11, 13 })
                foreach (var (name, rank) in tiedSpecs)
                    if (!TiedLanes.Any(l => l.P == p && l.Origin == name && l.Rank == rank))
                        TiedLanes.Add(new() { P = p, Origin = name, Rank = rank, Errors = 4097 });
            foreach (int p in new[] { 7, 11, 13 })
                foreach (var (name, rank) in new[] { ("H4", 46), ("H8", 44), ("H4", 42), ("H8", 40), ("H16", 40) })
                    if (!Loops.Any(l => l.P == p && l.Name == name && l.Rank == rank))
                        Loops.Add(new() { P = p, Name = name, Rank = rank });
            foreach (var l in Loops)
            {
                if (l.FeasibleTensorBest.Length > 0 && !FullFeasible(l.FeasibleTensorBest, l.P))
                {
                    l.FeasibleMinTensor = 4097;
                    l.FeasibleTensorBest = [];
                    l.FeasibleTensorBestZ = [];
                    l.FeasibleTensorBestSectors = [];
                    l.FeasibleTensorBestLoop = 4097;
                }
                if (l.FeasibleTensorBestZ.Length == 0 && l.TensorBest.Length == l.Rank * Width &&
                    l.TensorBestZ.Length > 0 && FullFeasible(l.TensorBest, l.P))
                {
                    l.FeasibleMinTensor = l.MinTensor;
                    l.FeasibleTensorBest = l.TensorBest;
                    l.FeasibleTensorBestZ = l.TensorBestZ;
                    l.FeasibleTensorBestSectors = l.TensorBestSectors;
                    l.FeasibleTensorBestLoop = l.TensorBestLoop;
                }
            }
        }

        private static double AdvanceLoop(LiveModularOrbit.LoopLane lane, int seed)
        {
            long tick = Stopwatch.GetTimestamp();
            var rng = new Random(seed);
            int p = lane.P;
            long age = lane.Visits - lane.TrajectoryStart;
            // Save independent factored records for both loop and tensor
            // objectives; alternate revisits across them and extend revisit
            // and low-error trajectories without delaying cold sparse draws.
            bool extended = (lane.Restarts > 0 && (lane.Restarts - 1) % 4 == 3) || lane.TrajErrors <= 32;
            bool fresh = lane.Current.Length == 0 || lane.CurrentErrors == 0 || age >= (extended ? 324 : 72) ||
                (!extended && lane.TrajStall >= 12 && age >= 36 && age % 6 == 0);
            int[] revTensorZ = lane.FeasibleTensorBestZ.Length > 0 ? lane.FeasibleTensorBestZ : lane.TensorBestZ;
            int[] revTensorSectors = lane.FeasibleTensorBestZ.Length > 0 ? lane.FeasibleTensorBestSectors : lane.TensorBestSectors;
            int revTensorLoop = lane.FeasibleTensorBestZ.Length > 0 ? lane.FeasibleTensorBestLoop : lane.TensorBestLoop;
            bool revisit = fresh && lane.Errors > 0 && lane.Restarts % 4 == 3 &&
                (lane.BestZ.Length > 0 || revTensorZ.Length > 0);
            bool useTensorRevisit = revisit && revTensorZ.Length > 0 &&
                (lane.BestZ.Length == 0 || (lane.Revisits & 1) == 1 && !revTensorZ.AsSpan().SequenceEqual(lane.BestZ));
            bool useSeed = lane.Restarts % 3 != 2;
            if (fresh)
            {
                lane.Sectors = revisit
                    ? (useTensorRevisit ? revTensorSectors : lane.BestSectors)
                    : LiveModularOrbit.Layout(lane.Name, lane.Rank, rng, useSeed, lane.Restarts);
                lane.Plan = null;
                lane.TrajectoryStart = lane.Visits;
            }
            var plan = lane.Plan ??= new LiveModularOrbit.LoopPlan(lane.Name, p, lane.Sectors);
            if (fresh)
            {
                int warm = 0;
                int revErrors = useTensorRevisit ? revTensorLoop : lane.Errors;
                lane.Current = revisit ? (useTensorRevisit ? revTensorZ : lane.BestZ) : plan.Draw(rng, out warm, useSeed);
                if (revisit)
                    lane.Revisits++;
                lane.TrajBest = (int[])lane.Current.Clone();
                lane.TrajErrors = revisit ? revErrors : 4097;
                lane.CurrentErrors = revisit ? revErrors : 4097;
                // Stored records are typically 6-layer optima; trigger Escape after
                // checking one axis unless that axis immediately improves.
                lane.LocalStall = revisit ? 5 : 0;
                lane.TrajStall = 0;
                lane.Warm += warm;
                lane.Restarts++;
            }
            else if (lane.LocalStall >= 6)
            {
                var anchor = lane.TrajBest.Length == lane.Current.Length ? lane.TrajBest : lane.Current;
                lane.Current = plan.Escape(anchor, rng);
                lane.CurrentErrors = 4097;
                lane.LocalStall = 0;
                lane.Escapes++;
            }
            // The best is stored as expanded factors, independent of any
            // subsequent change in stabilizer sector.
            int axis = (int)(lane.Visits++ % 6);
            var (z, errors) = plan.Solve(lane.Current, axis, rng);
            lane.Current = z;
            if (errors < lane.CurrentErrors)
                lane.LocalStall = 0;
            else
                lane.LocalStall++;
            lane.CurrentErrors = errors;
            if (errors < lane.TrajErrors)
            {
                lane.TrajErrors = errors;
                lane.TrajBest = (int[])z.Clone();
                lane.TrajStall = 0;
            }
            else
            {
                if (errors == lane.TrajErrors)
                    lane.TrajBest = (int[])z.Clone();
                lane.TrajStall++;
            }
            int[] x = plan.Expand(z);
            int full = CountFieldErrors(x, p);
            if ((full == 0) != (errors == 0) || x.Length != lane.Rank * Width || !HasProducts(x))
                throw new InvalidDataException("Loop and tensor disagree");
            bool fullSpans = LegRank(x, 0, p) == 16 && LegRank(x, 1, p) == 16 && LegRank(x, 2, p) == 16;
            if (fullSpans && full < lane.SpanMinTensor)
                lane.SpanMinTensor = full;
            bool fullFeasible = false;
            if (fullSpans && (full < lane.FeasibleMinTensor ||
                full == lane.FeasibleMinTensor && errors < lane.FeasibleTensorBestLoop))
            {
                var pr = PairedRanks(x, p);
                fullFeasible = pr[0] == lane.Rank && pr[1] == lane.Rank && pr[2] == lane.Rank;
            }
            lane.Ms += Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            // Sparse violations of BA = I_64 need not imply a sparse tensor
            // residual AB - I_64. Reward genuine FullFeasible (full spans, full
            // paired ranks, and >=64 matrix-rank sums) tensor gains directly.
            double tensorReward = 0, loopReward = 0;
            if (fullFeasible)
            {
                if (full < lane.FeasibleMinTensor && lane.FeasibleMinTensor < 4097)
                    tensorReward = Math.Log((lane.FeasibleMinTensor + 1.0) / (full + 1));
                lane.FeasibleMinTensor = full;
                lane.FeasibleTensorBest = x;
                lane.FeasibleTensorBestZ = z;
                lane.FeasibleTensorBestSectors = lane.Sectors;
                lane.FeasibleTensorBestLoop = errors;
            }
            if (full < lane.MinTensor || full == lane.MinTensor && errors < lane.TensorBestLoop)
            {
                if (full < lane.MinTensor && lane.MinTensor < 4097)
                    tensorReward = Math.Max(tensorReward, (fullFeasible ? 1.0 : fullSpans ? 0.5 : 0.25) * Math.Log((lane.MinTensor + 1.0) / (full + 1)));
                lane.MinTensor = full;
                lane.TensorBest = x;
                lane.TensorBestZ = z;
                lane.TensorBestSectors = lane.Sectors;
                lane.TensorBestLoop = errors;
            }
            if (errors < lane.Errors || errors == lane.Errors && full < lane.TensorErrors)
            {
                if (errors < lane.Errors && lane.Errors < 4097)
                    loopReward = 0.05 * Math.Log((lane.Errors + 1.0) / (errors + 1));
                lane.Errors = errors;
                lane.TensorErrors = full;
                lane.Best = x;
                lane.BestZ = z;
                lane.BestSectors = lane.Sectors;
                lane.Gains++;
            }
            return tensorReward + loopReward;
        }
    }
}
