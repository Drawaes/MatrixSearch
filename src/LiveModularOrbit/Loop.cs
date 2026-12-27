internal static unsafe partial class RankGpu
{
    private sealed partial class LiveModularOrbit
    {
        public sealed class LoopLane
        {
            public int P { get; set; }
            public int Rank { get; set; }
            public string Name { get; set; } = "";
            public int[] Sectors { get; set; } = [];
            public int[] Current { get; set; } = [];
            public int[] Best { get; set; } = [];
            public int Errors { get; set; } = 4097;
            public int TensorErrors { get; set; } = 4097;
            public int MinTensor { get; set; } = 4097;
            public int[] TensorBest { get; set; } = [];
            public long Visits { get; set; }
            public long Gains { get; set; }
            public long Restarts { get; set; }
            public long Warm { get; set; }
            public double Ms { get; set; }
        }

        // Each rank-one leg is a pair of four-vectors. A signed
        // stabilizer adds a second pair, with its sign on the left.
        // The 64 columns of each mode form a square cross-flattening.
        internal sealed class LoopPlan
        {
            private readonly Field field;
            private readonly int[][][] group;
            private readonly int p;
            private readonly int[] owner = new int[64], first = new int[64], size = new int[64];
            private readonly int[][,] maps;
            private readonly int[] ids;
            private readonly int[] starts;

            internal LoopPlan(string name, int prime, int[] sectors)
            {
                p = prime;
                field = Tables(name, p);
                group = Vertices(name, Library.Value);
                ids = sectors;
                starts = new int[ids.Length];
                maps = Enumerable.Range(0, 6).Select(_ => new int[64, 4]).ToArray();
                int col = 0;
                for (int b = 0; b < ids.Length; b++)
                {
                    starts[b] = col;
                    var sector = field.Types[ids[b]];
                    int h = Array.FindIndex(sector.Signs, 1, s => s >= 0);
                    int d = h < 0 ? 1 : 2;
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
                                if (j == 1) g = ComposeActions(g, group[h][v]);
                                int sign = j == 1 && a % 2 == 0 && (sector.Signs[h] & (1 << (a / 2))) != 0 ? -1 : 1;
                                for (int k = 0; k < 4; k++) maps[a][col, k] = sign * g[k];
                            }
                        }
                    }
                }
                if (col != 64) throw new InvalidDataException("Expected saturated matrix rank sum");
            }

            private int[] Vector(int[] z, int layer, int i)
            {
                var v = new int[4];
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
                    Array.Clear(z, right, 4);
                    for (int trial = 0; ; trial++)
                    {
                        if (trial == 128) throw new InvalidDataException("No dual column");
                        Array.Clear(z, left, 4);
                        z[left + rng.Next(4)] = 1;
                        if (trial >= 3) z[left + rng.Next(4)] = rng.Next(1, p);
                        var u = Vector(z, layer, i);
                        if (d == 1)
                        {
                            z[right + Array.IndexOf(u, 1)] = 1;
                            break;
                        }
                        var v = Vector(z, layer, i + 1);
                        bool found = false;
                        for (int j = 0; j < 4 && !found; j++)
                            for (int k = j + 1; k < 4 && !found; k++)
                            {
                                int det = Mod(u[j] * v[k] - u[k] * v[j], p);
                                if (det == 0) continue;
                                z[right + j] = Mod(v[k] * field.Inv[det], p);
                                z[right + k] = Mod(-v[j] * field.Inv[det], p);
                                found = true;
                            }
                        if (found) break;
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
                    int[] u = Vector(z, layer, t), v = d == 2 ? Vector(z, layer, t + 1) : new int[4];
                    bool found = false;
                    for (int i = 0; i < 4 && !found; i++)
                        for (int j = i; j < 4 && !found; j++)
                        {
                            int det = d == 1 ? u[i] : Mod(u[i] * v[j] - u[j] * v[i], p);
                            if (det == 0) continue;
                            for (int k = 0; k < 4; k++)
                            {
                                int val = d == 1 ? a[4 * i + k] : a[4 * i + k] * v[j] - a[4 * j + k] * v[i];
                                z[offset + 4 + k] = Mod(val * Reciprocal(det, p), p);
                            }
                            found = true;
                        }
                    if (!found) continue;
                    int[] r = Vector(z, layer + 1, t), s = d == 2 ? Vector(z, layer + 1, t + 1) : new int[4];
                    if (Enumerable.Range(0, 16).All(h => (u[h / 4] * r[h % 4] + v[h / 4] * s[h % 4]) % p == a[h])) return true;
                }
                return false;
            }

            internal int[] Draw(Random rng, out int warm, bool useSeed = true)
            {
                var z = new int[24 * ids.Length];
                warm = 0;
                var seen = new HashSet<string>();
                for (int b = 0; b < ids.Length; b++)
                {
                    int[] terms = Enumerable.Range(0, 48).ToArray();
                    rng.Shuffle(terms);
                    bool matched = false;
                    foreach (int term in terms)
                    {
                        if (!useSeed) break;
                        if (!Factor(z, b, term, 0) || !Factor(z, b, term, 1) || !Factor(z, b, term, 2)) continue;
                        int[] block = ExpandBlock(z, b);
                        var key = Convert.ToBase64String(LiveDefect.CanonicalProducts(
                            Array.ConvertAll(block, v => (byte)v), p));
                        if (!seen.Add(key)) continue;
                        matched = true;
                        warm++;
                        break;
                    }
                    if (!matched) Dual(z, b, rng);
                }
                return z;
            }

            private int[] ExpandBlock(int[] z, int b)
            {
                int[] x = new int[field.Types[ids[b]].Size * Width];
                int i = starts[b];
                for (int t = 0; t < x.Length; t += Width)
                {
                    int d = size[i];
                    for (int a = 0; a < 3; a++)
                        for (int k = 0; k < d; k++)
                        {
                            int[] left = Vector(z, 2 * a, i + k), right = Vector(z, 2 * a + 1, i + k);
                            for (int h = 0; h < 16; h++)
                            {
                                int pos = t + 16 * a + h;
                                x[pos] = (x[pos] + left[h / 4] * right[h % 4]) % p;
                            }
                        }
                    i += d;
                }
                return x;
            }

            internal int[] Expand(int[] z) => Enumerable.Range(0, ids.Length).SelectMany(b => ExpandBlock(z, b)).ToArray();

            // R_i^T V_j W_i L_j, with i,j indexing individual columns
            // of the U factors. One scalar layer is linear across all
            // representatives. An exact solution must give I_64.
            private int[] Matrix(int[] z)
            {
                var f = Enumerable.Range(0, 6).Select(a => Enumerable.Range(0, 64).Select(i => Vector(z, a, i)).ToArray()).ToArray();
                int Dot(int[] a, int[] b) => (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]) % p;
                int[] result = new int[4096];
                for (int i = 0; i < 64; i++)
                    for (int j = 0; j < 64; j++)
                    {
                        int value = 0;
                        for (int k = first[j]; k < first[j] + size[j]; k++)
                            for (int m = first[i]; m < first[i] + size[i]; m++)
                                value += Dot(f[1][i], f[2][k]) * Dot(f[3][k], f[4][m]) * Dot(f[5][m], f[0][j]);
                        result[64 * i + j] = value % p;
                    }
                return result;
            }

            private static int Target(int h) => h % 65 == 0 ? 1 : 0;
            internal int Errors(int[] z) => Matrix(z).Where((v, i) => v != Target(i)).Count();

            // At fixed rank sum 64 an exact endpoint has every diagonal
            // block equal to I_d. Preserve these identities exactly. They
            // force all three matrix ranks to remain d, since every map
            // in R_i^T V_i W_i L_i must have rank at least d.
            private void CheckDiagonal(int[] value)
            {
                for (int i = 0; i < 64; i++)
                    for (int j = first[i]; j < first[i] + size[i]; j++)
                        if (value[64 * i + j] != Target(64 * i + j))
                            throw new InvalidDataException("Diagonal loop lost");
            }

            // The other images have conjugate self-contractions. Use
            // only the first product of each representative for the
            // local nullspace and check all images after the solve.
            private IEnumerable<int[]> Kernel(int[][] columns, int i)
            {
                var piv = new int[4][];
                for (int r = i; r < i + size[i]; r++)
                    for (int c = i; c < i + size[i]; c++)
                    {
                        int[] row = columns.Select(v => v[64 * r + c]).ToArray();
                        for (int j = 0; j < 4; j++)
                        {
                            int v = row[j];
                            if (v == 0) continue;
                            if (piv[j] == null)
                            {
                                piv[j] = Array.ConvertAll(row, x => x * field.Inv[v] % p);
                                break;
                            }
                            for (int k = j; k < 4; k++) row[k] = Mod(row[k] - v * piv[j][k], p);
                        }
                    }
                for (int j = 0; j < 4; j++) if (piv[j] == null)
                {
                    int[] v = new int[4];
                    v[j] = 1;
                    for (int k = j - 1; k >= 0; k--) if (piv[k] != null)
                        for (int h = k + 1; h < 4; h++) v[k] = Mod(v[k] - piv[k][h] * v[h], p);
                    yield return v;
                }
            }

            internal (int[] Z, int Errors, float Ms) Solve(int[] z, int layer, Random rng, int trials)
            {
                int[] value = Matrix(z);
                CheckDiagonal(value);
                byte[] rhs = new byte[4096];
                for (int h = 0; h < 4096; h++) rhs[h] = (byte)Mod(Target(h) - value[h], p);
                List<(int Offset, int[] Direction)> vars = [];
                List<int> terms = [], offsets = [0];
                // A cell depends on exactly one orbit at the chosen layer.
                // Four evaluations give every Jacobian column in this layer.
                var columns = new int[4][];
                for (int k = 0; k < 4; k++)
                {
                    var direction = z.ToArray();
                    for (int b = 0; b < ids.Length; b++)
                        for (int j = 0; j < 4; j++) direction[b * 24 + 4 * layer + j] = j == k ? 1 : 0;
                    columns[k] = Matrix(direction);
                }
                bool byRow = layer is 1 or 4 or 5;
                for (int b = 0; b < ids.Length; b++)
                    foreach (var dir in Kernel(columns, starts[b]))
                    {
                        vars.Add((24 * b + 4 * layer, dir));
                        for (int h = 0; h < 4096; h++)
                        {
                            if (owner[byRow ? h / 64 : h % 64] != b) continue;
                            int v = 0;
                            for (int k = 0; k < 4; k++) v += columns[k][h] * dir[k];
                            v %= p;
                            if (v != 0) terms.Add((h << 8) | (v << 4) | field.Inv[v]);
                        }
                        offsets.Add(terms.Count);
                    }
                if (terms.Count == 0) return (z, rhs.Count(v => v != 0), 0);
                int n = vars.Count;
                int[] scores = new int[trials];
                byte[] delta = new byte[n * trials];
                float ms;
                fixed (int* off = offsets.ToArray(), nz = terms.ToArray(), costs = scores)
                fixed (byte* target = rhs, d = delta)
                {
                    int rc = FieldModes(p, 4096, n, 1, trials, 2, (uint)rng.Next(), off, nz, target, d, costs, out ms);
                    if (rc != 0) throw new InvalidOperationException($"CUDA loop solve failed ({rc})");
                }
                int best = Array.IndexOf(scores, scores.Min());
                int[] y = z.ToArray();
                for (int j = 0; j < n; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        int pos = vars[j].Offset + k;
                        y[pos] = (y[pos] + delta[n * best + j] * vars[j].Direction[k]) % p;
                    }
                var check = Matrix(y);
                CheckDiagonal(check);
                if (check.Where((v, i) => v != Target(i)).Count() != scores[best]) throw new InvalidDataException("Factored loop replay");
                return (y, scores[best], ms);
            }
        }

        internal static int[] Layout(string name, int rank, Random rng)
        {
            int order = int.Parse(name[1..]);
            int free = (2 * rank - 64) / order, paired = 2 * (64 - rank) / order;
            if (free * order + paired * order / 2 != rank) throw new InvalidDataException("Loop rank");
            return [..new int[free],..Enumerable.Range(0,paired).Select(i=>
                i%4==3?rng.Next(1,order==4?5:9):order>4 && i%2==1?6:1)];
        }
    }

    private sealed partial class LiveState
    {
        public List<LiveModularOrbit.LoopLane> Loops { get; set; } = [];
        public long LoopVisits { get; set; }
        internal void InitializeLoops()
        {
            foreach (int p in new[] { 7, 11, 13 })
                foreach (var (name, rank) in new[] { ("A4", 45), ("SkewS3", 42) })
                    if (!TiedLanes.Any(l => l.P == p && l.Origin == name))
                        TiedLanes.Add(new() { P = p, Origin = name, Rank = rank, Errors = 4097 });
            foreach (int p in new[] { 7, 11, 13 })
                foreach (var (name, rank) in new[] { ("H4", 46), ("H8", 44), ("H4", 42), ("H8", 40), ("H16", 40) })
                    if (!Loops.Any(l => l.P == p && l.Name == name && l.Rank == rank))
                        Loops.Add(new() { P = p, Name = name, Rank = rank });
        }

        private readonly Dictionary<LiveModularOrbit.LoopLane, LiveModularOrbit.LoopPlan> loopPlans = new();

        internal (int[]? Hit, double Ms, double Reward) LoopStep(int seed, int trials = 2048)
        {
            var lane = Loops[(int)(LoopVisits++ % Loops.Count)];
            var rng = new Random(seed);
            int p = lane.P;
            bool fresh = lane.Current.Length == 0 || lane.Visits % 36 == 0;
            if (fresh) lane.Sectors = LiveModularOrbit.Layout(lane.Name, lane.Rank, rng);
            if (fresh || !loopPlans.TryGetValue(lane, out var plan))
                loopPlans[lane] = plan = new LiveModularOrbit.LoopPlan(lane.Name, p, lane.Sectors);
            if (fresh)
            {
                lane.Current = plan.Draw(rng, out int warm, lane.Restarts % 3 != 2);
                lane.Warm += warm;
                lane.Restarts++;
            }
            // The best is stored as expanded factors, independent of any
            // subsequent change in stabilizer sector.
            int axis = (int)(lane.Visits++ % 6);
            var (z, errors, ms) = plan.Solve(lane.Current, axis, rng, trials);
            lane.Ms += ms;
            lane.Current = z;
            int[] x = plan.Expand(z);
            int full = FieldResidual(x, p).Count(v => v != 0);
            if ((full == 0) != (errors == 0) || x.Length != lane.Rank * Width || !HasProducts(x))
                throw new InvalidDataException("Loop and tensor disagree");
            if (full == 0) return (Lift(x, p, 48), ms, 4);
            // Sparse violations of the reverse product need not imply a
            // sparse tensor residual. Keep independent records for both.
            double reward = 0;
            if (full < lane.MinTensor)
            {
                if (lane.MinTensor < 4097) reward = Math.Log((lane.MinTensor + 1.0) / (full + 1));
                lane.MinTensor = full;
                lane.TensorBest = x;
                if (full <= 64) OfferOrbit(p, "loop/" + lane.Name, x, full);
            }
            if (errors > lane.Errors || errors == lane.Errors && full >= lane.TensorErrors)
                return (null, ms, reward);
            if (lane.Errors < 4097) reward = Math.Max(reward, Math.Log((lane.Errors + 1.0) / (errors + 1)));
            lane.Errors = errors;
            lane.TensorErrors = full;
            lane.Best = x;
            lane.Gains++;
            return (null, ms, reward);
        }
    }
}
