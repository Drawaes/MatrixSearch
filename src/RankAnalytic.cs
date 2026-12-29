using System.Diagnostics;
using System.Numerics;
using System.Text.Json;

internal static partial class RankGpu
{
    // Coordinates are cyclic: a term is coefficient vector times a matrix b*cᵀ.
    private sealed record AnchorCase(int Prime, int Axis, int[] Pairs, string Id);
    private sealed class JointFit(int p, int[][] slices, int[][] pairs)
    {
        public long LeftChecked, CompatibleLeft, CompatibleBoth, RankCuts, SpanCuts;
        public int Unresolved;
        public string Reason = "";
        public int[]? Answer;
        private static IEnumerable<int[]> Lines(int size, int field)
        {
            var v = new int[size];
            for (int t = 0, scale = 1; t < size; t++, scale *= field)
                for (int index = 0; index < scale; index++)
                {
                    int z = index;
                    for (int j = 0; j < t; j++, z /= field)
                        v[j] = z % field;
                    v[t] = 1;
                    yield return v;
                }
        }

        // RREF including optional right hand sides. Keep the free columns for
        // nullspaces, even if the eight retained factors are dependent.
        private int[] Eliminate(int[][] m, int columns)
        {
            var pivots = new List<int>();
            for (int j = 0; j < columns && pivots.Count < m.Length; j++)
            {
                int r = pivots.Count, i = r;
                while (i < m.Length && m[i][j] == 0)
                    i++;
                if (i == m.Length)
                    continue;
                (m[r], m[i]) = (m[i], m[r]);
                int inv = Reciprocal(m[r][j], p);
                for (int k = j; k < m[r].Length; k++)
                    m[r][k] = m[r][k] * inv % p;
                for (int h = 0; h < m.Length; h++)
                {
                    if (h == r || m[h][j] == 0)
                        continue;
                    int a = p - m[h][j];
                    for (int k = j; k < m[h].Length; k++)
                        m[h][k] = (m[h][k] + a * m[r][k]) % p;
                }
                pivots.Add(j);
            }
            return pivots.ToArray();
        }

        private int[][] Null8(int[][] rows)
        {
            int[] pivots = Eliminate(rows, 8);
            return Enumerable.Range(0, 8).Except(pivots).Select(j =>
            {
                int[] v = new int[8];
                v[j] = 1;
                for (int i = 0; i < pivots.Length; i++)
                    v[pivots[i]] = Mod(-rows[i][j], p);
                return v;
            }).ToArray();
        }

        private static int Dot(int[] u, int[] v, int offset = 0)
        {
            int sum = 0;
            for (int i = 0; i < 8; i++)
                sum += u[i] * v[i + offset];
            return sum;
        }
        private int[][]? InverseFactors(int offset)
        {
            var matrix = Enumerable.Range(0, 8).Select(i => Enumerable.Range(0, 16)
                .Select(j => j < 8 ? pairs[j][i + offset] : j == i + 8 ? 1 : 0).ToArray()).ToArray();
            return Eliminate(matrix, 8).Length == 8 ? matrix.Select(row => row[8..]).ToArray() : null;
        }

        // If M_s = sum_i a_si b_i c_iᵀ + R_s and R has <=7 terms, there
        // exist u,v != 0 with uᵀ R_s = R_s v = 0 simultaneously for all s.
        // In particular u annihilates every M_s times ker(Cᵀ).
        private int[][] PossibleNull(int offset)
        {
            var orthogonal = Null8(pairs.Select(t => t[offset..(offset + 8)]).ToArray());
            var rows = new List<int[]>();
            foreach (var w in orthogonal)
                foreach (var m in slices)
                {
                    var r = new int[8];
                    for (int i = 0; i < 8; i++)
                        for (int j = 0; j < 8; j++)
                            r[i] += w[j] * m[offset == 8 ? 8 * i + j : 8 * j + i];
                    rows.Add(Array.ConvertAll(r, x => x % p));
                }
            return Null8(rows.ToArray());
        }

        public string Solve()
        {
            var left = InverseFactors(0);
            var right = InverseFactors(8);
            if (left == null || right == null)
            {
                var u = PossibleNull(8);
                var v = PossibleNull(0);
                if (u.Length == 0 || v.Length == 0)
                    return "support";
                if (u.Length + v.Length > 10)
                    return "open-support";
                // Solve all contractions together. The same eight coefficients
                // have to satisfy both the left and the right equations.
                foreach (var x in Lines(u.Length, p))
                {
                    var a = Combine(x, u);
                    LeftChecked++;
                    foreach (var y in Lines(v.Length, p))
                    {
                        var b = Combine(y, v);
                        var eq = Enumerable.Range(0, 16).Select(_ => new int[16]).ToArray();
                        for (int j = 0; j < 8; j++)
                            for (int k = 0; k < 8; k++)
                            {
                                eq[j][k] = Dot(a, pairs[k]) % p * pairs[k][8 + j] % p;
                                eq[j + 8][k] = Dot(b, pairs[k], 8) % p * pairs[k][j] % p;
                                for (int i = 0; i < 8; i++)
                                {
                                    eq[j][8 + k] += a[i] * slices[k][8 * i + j];
                                    eq[j + 8][8 + k] += b[i] * slices[k][8 * j + i];
                                }
                                eq[j][8 + k] %= p;
                                eq[j + 8][8 + k] %= p;
                            }
                        int[] piv = Eliminate(eq, 8);
                        if (eq.Skip(piv.Length).Any(row => row.AsSpan(8).ContainsAnyExcept(0)))
                            continue;
                        CompatibleBoth++;
                        if (piv.Length < 8)
                        {
                            Reason = "free" + (8 - piv.Length);
                            Unresolved++;
                            continue;
                        }
                        int[][] residual = slices.Select(row => row.ToArray()).ToArray();
                        int[][] alpha = eq.Take(8).Select(row => row[8..]).ToArray();
                        for (int t = 0; t < 8; t++)
                        {
                            var matrix = PairVector(pairs[t], p);
                            for (int k = 0; k < 8; k++)
                                for (int j = 0; j < 64; j++)
                                    residual[k][j] = Mod(residual[k][j] - alpha[t][k] * matrix[j], p);
                        }
                        TryResidual(residual, alpha, null, null);
                        if (Answer != null)
                            return "solved";
                    }
                }
            }
            else
                SolveDiagonal(left, right);
            if (Answer != null)
                return "solved";
            if (Unresolved > 0)
                return "open-null";
            return CompatibleBoth > 0 ? "seven-term" : "joint-null";
        }
        private int[] Combine(int[] x, int[][] basis)
        {
            var v = new int[8];
            for (int i = 0; i < x.Length; i++)
                for (int j = 0; j < 8; j++)
                    v[j] += x[i] * basis[i][j];
            for (int j = 0; j < 8; j++)
                v[j] %= p;
            return v;
        }

        // Change coordinates so all eight fixed pairs are diagonal units.
        // The contraction u determines every diagonal coefficient on its
        // support. Solve for v by stacking all those rows across the slices.
        private void SolveDiagonal(int[][] left, int[][] right)
        {
            var target = new int[512];
            for (int s = 0; s < 8; s++)
                for (int i = 0; i < 8; i++)
                    for (int j = 0; j < 8; j++)
                    {
                        int z = 0;
                        for (int h = 0; h < 8; h++)
                            for (int k = 0; k < 8; k++)
                                z += left[i][h] * slices[s][8 * h + k] * right[j][k];
                        target[s * 64 + 8 * i + j] = z % p;
                    }
            int[] diag = new int[64], mat = new int[64], row = new int[8], inv = new int[p];
            for (int j = 1; j < p; j++)
                inv[j] = Reciprocal(j, p);
            foreach (var u in Lines(8, p))
            {
                LeftChecked++;
                bool valid = true;
                // Check zero coordinates first: a nonzero contraction there
                // cannot be cancelled by any retained term.
                for (int pass = 0; pass < 2 && valid; pass++)
                    for (int j = 0; j < 8 && valid; j++)
                    {
                        if ((u[j] == 0) != (pass == 0))
                            continue;
                        for (int s = 0; s < 8; s++)
                        {
                            int z = 0;
                            for (int i = 0; i < 8; i++)
                                z += u[i] * target[64 * s + 8 * i + j];
                            if (pass == 0 && z % p != 0)
                            {
                                valid = false;
                                break;
                            }
                            diag[8 * j + s] = z * inv[u[j]] % p;
                        }
                    }
                if (!valid)
                    continue;
                CompatibleLeft++;
                int pivots = 0;
                for (int s = 0; s < 8 && pivots != 255; s++)
                    for (int i = 0; i < 8 && pivots != 255; i++)
                    {
                        if (u[i] == 0)
                            continue;
                        Array.Copy(target, 64 * s + 8 * i, row, 0, 8);
                        row[i] = Mod(row[i] - diag[8 * i + s], p);
                        for (int j = 0; j < 8; j++)
                        {
                            int z = Mod(row[j], p);
                            if (z == 0)
                                continue;
                            if ((pivots & (1 << j)) == 0)
                            {
                                pivots |= 1 << j;
                                for (int k = j + 1; k < 8; k++)
                                    mat[j * 8 + k] = Mod(row[k] * inv[z], p);
                                break;
                            }
                            for (int k = j + 1; k < 8; k++)
                                row[k] -= z * mat[8 * j + k];
                        }
                    }
                if (pivots == 255)
                    continue;
                int free = 8 - BitOperations.PopCount((uint)pivots);
                if (free > 4)
                {
                    Reason = "right";
                    Unresolved++;
                    continue;
                }
                foreach (var y in Lines(free, p))
                {
                    int[] v = new int[8];
                    for (int j = 7, h = 0; j >= 0; j--)
                    {
                        if ((pivots & (1 << j)) == 0)
                            v[j] = y[h++];
                        else
                        {
                            for (int k = j + 1; k < 8; k++)
                                v[j] -= mat[8 * j + k] * v[k];
                            v[j] = Mod(v[j], p);
                        }
                    }
                    bool loose = false;
                    valid = true;
                    for (int i = 0; i < 8 && valid; i++)
                        if (u[i] == 0)
                        {
                            if (v[i] == 0)
                                loose = true;
                            for (int s = 0; s < 8; s++)
                            {
                                int z = Dot(v, target, 64 * s + 8 * i) % p;
                                if (v[i] == 0 && z != 0)
                                {
                                    valid = false;
                                    break;
                                }
                                diag[i * 8 + s] = z * inv[v[i]] % p;
                            }
                        }
                    if (!valid)
                        continue;
                    CompatibleBoth++;
                    if (loose)
                    {
                        Reason = "loose" + Enumerable.Range(0, 8).Count(i => u[i] == 0 && v[i] == 0);
                        Unresolved++;
                        continue;
                    }
                    int[][] residual = target.Chunk(64).ToArray();
                    for (int s = 0; s < 8; s++)
                        for (int i = 0; i < 8; i++)
                            residual[s][9 * i] = Mod(residual[s][9 * i] - diag[i * 8 + s], p);
                    TryResidual(residual, diag.Chunk(8).ToArray(), left, right);
                    if (Answer != null)
                        return;
                }
            }
        }

        private void TryResidual(int[][] residual, int[][] alpha, int[][]? left, int[][]? right)
        {
            var tensor = residual.SelectMany(x => x).ToArray();
            var modes = Enumerable.Range(0, 3).Select(h => MakeSpaceProblem(tensor, [], p, h).Slices).ToArray();
            var bases = modes.Select(m => RankPairEquations.Independent(m, p)).ToArray();
            if (bases.Any(b => b.Length > 7))
            {
                RankCuts++;
                return;
            }
            // A full unfolding forces all seven product matrices to lie in
            // that slice span. Enumerate its projective lines exactly.
            int h = Array.FindIndex(bases, b => b.Length == 7);
            bool forced = h >= 0;
            if (!forced)
                h = 0;
            int n = bases[h].Length;
            var span = new PairSpan(p);
            var terms = new List<int[]>();
            var m = new int[64 + n];
            foreach (var line in Lines(n, p))
            {
                Array.Clear(m);
                for (int i = 0; i < n; i++)
                    if (line[i] != 0)
                        for (int j = 0; j < 64; j++)
                            m[j] += line[i] * bases[h][i][j];
                for (int j = 0; j < 64; j++)
                    m[j] %= p;
                int k = Array.FindIndex(m, z => z != 0);
                int pivot = m[k];
                bool one = true;
                for (int i = 0; i < 64 && one; i++)
                    one = m[i] * pivot % p == m[8 * (i / 8) + k % 8] * m[8 * (k / 8) + i % 8] % p;
                if (!one)
                    continue;
                m[64 + terms.Count] = 1;
                if (!span.Add(m))
                    continue;
                int[] q = new int[24];
                for (int i = 0; i < 8; i++)
                {
                    q[(8 * h + 8 + i) % 24] = m[8 * i + k % 8];
                    q[(8 * h + 16 + i) % 24] = m[8 * (k / 8) + i] * Reciprocal(pivot, p) % p;
                }
                terms.Add(q);
                if (terms.Count == n)
                    break;
            }
            if (terms.Count < n)
            {
                if (forced)
                    SpanCuts++;
                else
                {
                    Reason = "thin" + string.Join("-", bases.Select(b => b.Length));
                    Unresolved++;
                }
                return;
            }
            for (int s = 0; s < 8; s++)
            {
                var v = new int[64 + n];
                modes[h][s].CopyTo(v, 0);
                if (!span.Contains(v))
                    throw new InvalidDataException("Residual span mismatch");
                for (int i = 0; i < n; i++)
                    terms[i][8 * h + s] = Mod(-v[64 + i], p);
            }
            if (left != null && right != null)
                foreach (var t in terms)
                {
                    var q = t.ToArray();
                    for (int i = 0; i < 16; i++)
                    {
                        int value = 0;
                        for (int j = 0; j < 8; j++)
                            value += pairs[j][i] * q[(i < 8 ? 8 : 16) + j];
                        t[8 + i] = value % p;
                    }
                }
            for (int i = 0; i < 8; i++)
                if (alpha[i].Any(z => z != 0))
                    terms.Add([.. alpha[i], .. pairs[i]]);
            Answer = terms.SelectMany(t => t).ToArray();
            if (!BenchTensor(Answer, p).SequenceEqual(slices.SelectMany(x => x)))
                throw new InvalidDataException("Joint reconstruction mismatch");
        }
    }

    private static void CheckJoint()
    {
        foreach (int p in new[] { 3, 5 })
        {
            // Projected low-weight count on subspaces known to be
            // completable by fifteen coordinate matrices.
            foreach (int n in new[] { 12, 13, 14, 15 })
            {
                int known = n - 7;
                var space = Enumerable.Range(0, n).Select(i => new int[64]).ToArray();
                for (int i = 0; i < n; i++)
                {
                    space[i][i] = 1;
                    if (i >= known)
                        for (int j = n; j < 15; j++)
                            space[i][j] = (i + j + i * j) % p;
                }
                int need = 8 - p;
                if (n <= 13 && RankPairEquations.PowerBound(space, known, p, 16 - n, need) < need ||
                    n >= 13 && RankPairEquations.PowerBound(space, known, p) < 7)
                    throw new InvalidDataException("False exclusion on coordinate completion");
            }
            // Six fixed off-diagonal units and seven coupled diagonal
            // pairs have an explicit completion using eight diagonal units.
            var mixed = Enumerable.Range(0, 13).Select(_ => new int[64]).ToArray();
            for (int i = 0; i < 6; i++)
                mixed[i][8 * i + (i + 1) % 6] = 1;
            for (int i = 0; i < 7; i++)
                mixed[6 + i][9 * i] = mixed[6 + i][63] = 1;
            int splitChecks = 0;
            var lines = Enumerable.Range(0, 8 - p).Select(i =>
            {
                var line = new int[64];
                line[i] = 1;
                return line;
            }).ToList();
            if (RankPairEquations.SplitBound(mixed, 6, p, 8 - p, lines, ref splitChecks) || splitChecks < 8 - p)
                throw new InvalidDataException("False exclusion on planted rank-two splits");
            foreach (bool singular in new[] { false, true })
            {
                Random rng = new(413 + p);
                int[] hidden = new int[15 * 24];
                for (int i = 0; i < 8; i++)
                {
                    for (int j = 0; j < 8; j++)
                        hidden[24 * i + j] = rng.Next(p);
                    hidden[24 * i + 8 + i] = 1;
                    hidden[24 * i + 16 + (singular && i == 7 ? 6 : i)] = 1;
                }
                for (int i = 0; i < 7; i++)
                {
                    int k = 24 * (8 + i);
                    hidden[k + i] = hidden[k + 8 + i] = hidden[k + 16 + i] = 1;
                    hidden[k + 15] = hidden[k + 23] = p - 1;
                }
                // Independently scramble the three legs. Pass no coefficients or
                // complementary pairs to the reconstruction algorithm.
                for (int step = 0; step < 120; step++)
                {
                    int offset = rng.Next(3) * 8, i = rng.Next(8), j = (i + rng.Next(1, 8)) % 8;
                    for (int k = offset; k < hidden.Length; k += 24)
                        hidden[k + i] = (hidden[k + i] + hidden[k + j]) % p;
                }
                var problem = MakeSpaceProblem(BenchTensor(hidden, p), hidden[..192], p, 0);
                var fit = new JointFit(p, problem.Slices, problem.Pairs);
                string outcome = fit.Solve();
                if (fit.Answer == null || fit.Answer.Length > 360)
                    throw new InvalidDataException($"Positive control p={p}, singular={singular}: {outcome}");
                var x = RankPairEquations.Independent(problem.Pairs.Select(t => PairVector(t, p)).Concat(problem.Slices), p);
                if (x.Length is >= 13 and <= 15 && RankPairEquations.PowerBound(x, 8, p) < x.Length - 8)
                    throw new InvalidDataException("False exclusion on planted control");
                Console.WriteLine($"F{p}, singular={singular}, reconstructed {fit.Answer.Length / 24} terms exactly");
            }
        }
    }

    private static AnchorCase[] ReadAnchors(string path)
    {
        using var f = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var json = JsonDocument.Parse(f);
        var pool = json.RootElement.GetProperty("History")[0].GetProperty("Core")
            .GetProperty("Spaces").GetProperty("Pool").Deserialize<SpaceSeed[]>()!;
        return (from s in pool
                where s.Independent >= 12 && s.Partial?.Length == 288
                let prob = MakeSpaceProblem(FieldTarget(s.P), s.Partial!, s.P, s.Axis)
                select new AnchorCase(s.P, s.Axis, prob.Pairs.SelectMany(v => v).ToArray(), s.Key.ToString("x16"))).ToArray();
    }

    private static IEnumerable<AnchorCase> SampleAnchors(int count)
    {
        var rng = new Random(931);
        foreach (var prob in SpaceProblems.Value)
        {
            int done = 0;
            for (int i = 0; i < count * 100 && done < count; i++)
            {
                var pairs = SplitSlice(prob, rng);
                if (pairs.Count != 8)
                    continue;
                yield return new(prob.P, prob.Axis, pairs.SelectMany(t => t).ToArray(), $"slice{done++}");
            }
        }
    }

    internal static void Analytic(string[] args)
    {
        string? checkpoint = null, input = null;
        bool certified = false;
        string output = "results/analytic/run";
        int threads = 4, samples = 0, keep = 8;
        for (int i = 1; i < args.Length; i++)
            switch (args[i])
            {
                case "--checkpoint":
                    checkpoint = args[++i];
                    break;
                case "--input":
                    input = args[++i];
                    break;
                case "--certified":
                    certified = true;
                    break;
                case "--output":
                    output = args[++i];
                    break;
                case "--threads":
                    threads = int.Parse(args[++i]);
                    break;
                case "--samples":
                    samples = int.Parse(args[++i]);
                    break;
                case "--keep":
                    keep = int.Parse(args[++i]);
                    break;
                default:
                    throw new ArgumentException(args[i]);
            }
        if (checkpoint != null && input != null || certified && (checkpoint != null || input != null) ||
            samples < 0 || threads < 1 || keep is < 5 or > 8)
            throw new ArgumentException("Invalid analytical options");
        if (Directory.Exists(output) && Directory.EnumerateFileSystemEntries(output).Any())
            throw new ArgumentException("Choose an empty analysis directory");
        var clock = Stopwatch.StartNew();
        CheckJoint();
        var control = Array.ConvertAll(CoreFixture.Value.Full, x => x * (Scale / 4));
        if (!Exact(control))
            throw new InvalidDataException("Invalid 48 control");
        SaveSolution(Path.Combine(output, "control"), new(48, 0, -1, 0, 0, "control", 0,
            Array.ConvertAll(control, x => x / (double)Scale)), control);
        AnchorCase[] anchors = input != null ? JsonSerializer.Deserialize<AnchorCase[]>(File.ReadAllText(input))! :
            checkpoint != null ? ReadAnchors(checkpoint) : certified ? CertifiedAnchors.Value : [];
        if (checkpoint != null && anchors.Length == 0)
            throw new InvalidDataException("No twelve-pair seeds");
        anchors = [.. anchors, .. SampleAnchors(samples)];
        Program.Save(Path.Combine(output, "input.json"), anchors);
        Console.WriteLine($"Starting {anchors.Length} cases");
        var reports = new object[anchors.Length];
        int total = 0, open = 0, hits = 0, lifts = 0, polynomials = 0;
        long checkedLines = 0;
        object sync = new();
        Parallel.ForEach(System.Collections.Concurrent.Partitioner.Create(Enumerable.Range(0, anchors.Length),
            System.Collections.Concurrent.EnumerablePartitionerOptions.NoBuffering),
            new ParallelOptions { MaxDegreeOfParallelism = threads }, idx =>
        {
            var seed = anchors[idx];
            int p = seed.Prime, h = seed.Axis;
            if (p is not (3 or 5) || h is < 0 or > 2 || seed.Pairs.Length is not (96 or 128 or 192)
                || seed.Pairs.Any(z => z < 0 || z >= p))
                throw new InvalidDataException("Bad input");
            var pairs = seed.Pairs.Chunk(16).ToArray();
            var matrices = pairs.Select(t => PairVector(t, p)).ToArray();
            if (RankPairEquations.Independent(matrices, p).Length != pairs.Length)
                throw new InvalidDataException("Dependent pairs");
            var slices = MakeSpaceProblem(FieldTarget(p), [], p, h).Slices;
            var cache = new Dictionary<int, bool>();
            var excludedSpaces = new HashSet<int>();
            int calls = 0, splitChecks = 0, splitCuts = 0;
            var bySize = new Dictionary<int, Dictionary<string, int>>();
            var counts = new Dictionary<string, int>();
            var dimensions = new Dictionary<int, int>();
            var unresolved = new List<int>();
            int modular = 0, exact = 0;
            long left = 0, compatible = 0, both = 0, rankCuts = 0, spanCuts = 0;
            int[] Indices(int mask) => Enumerable.Range(0, pairs.Length).Where(i => (mask >> i & 1) != 0).ToArray();
            string Test(int mask)
            {
                var indices = Indices(mask);
                var span = new PairSpan(p);
                foreach (int i in indices)
                    span.Add(matrices[i]);
                foreach (var s in slices)
                    span.Add(s);
                int n = span.Rows.Count;
                dimensions[n] = dimensions.GetValueOrDefault(n) + 1;
                if (n > 15)
                    return "dimension";
                // Any rank-one basis completing X must span all the
                // other known rank-one matrices lying in X as well.
                int closure = mask;
                for (int j = 0; j < pairs.Length; j++)
                    if ((mask >> j & 1) == 0 && span.Contains(matrices[j].ToArray()))
                        closure |= 1 << j;
                if (excludedSpaces.Contains(closure))
                    return "same-space";
                if (n >= 13 || n == 12 && indices.Length < 8 && BitOperations.PopCount((uint)closure) < 8)
                {
                    if (!cache.TryGetValue(closure, out bool cut))
                    {
                        var all = Indices(closure);
                        var x = RankPairEquations.Independent(all.Select(j => matrices[j]).Concat(slices), p);
                        if (x.Length != n)
                            throw new InvalidDataException("Closure mismatch");
                        int q = n - all.Length;
                        calls++;
                        // X/H is a code in at most 15-|H| coordinates. In a
                        // parity check of rank c <= 15-n, delete columns
                        // participating in dependencies of size <= c, one
                        // at a time. The resulting words are independent.
                        // Projecting from c-2 surviving independent columns
                        // leaves at most p+1 projective points on a line,
                        // hence remaining code dimension <= p-1. For c=0
                        // or 1, words of weight <=2 span the whole code.
                        int need = q - p + 1;
                        List<int[]>? lines = n == 13 && all.Length == 6 ? new() : null;
                        cut = n is 12 or 13 && need > 0 &&
                            RankPairEquations.PowerBound(x, all.Length, p, 16 - n, need, lines) < need;
                        if (!cut && lines != null && RankPairEquations.SplitBound(x, all.Length, p, need, lines, ref splitChecks))
                        {
                            cut = true;
                            splitCuts++;
                        }
                        if (!cut && n >= 13)
                            cut = RankPairEquations.PowerBound(x, all.Length, p) < q;
                        cache.Add(closure, cut);
                    }
                    if (cut)
                        return "minors";
                }
                if (indices.Length < 8)
                {
                    unresolved.Add(mask);
                    return "open-space";
                }
                var fit = new JointFit(p, slices, indices.Select(i => pairs[i]).ToArray());
                string status = fit.Solve();
                left += fit.LeftChecked;
                compatible += fit.CompatibleLeft;
                both += fit.CompatibleBoth;
                rankCuts += fit.RankCuts;
                spanCuts += fit.SpanCuts;
                if (status.StartsWith("open"))
                {
                    unresolved.Add(mask);
                    status += fit.Reason;
                }
                else if (fit.Answer == null)
                    excludedSpaces.Add(closure);
                if (fit.Answer is { } answer)
                {
                    int[] core = new int[answer.Length];
                    for (int j = 0; j < core.Length; j++)
                        core[j / 24 * 24 + (8 * h + j) % 24] = answer[j];
                    var proof = TryCoreLift(core, p, out int depth);
                    string path = Path.Combine(output, $"hit-{idx}-{mask}");
                    Program.Save(Path.Combine(path, "modular.json"), new { p, core, depth, mask });
                    modular++;
                    if (proof != null)
                    {
                        if (!Exact(proof))
                            throw new InvalidDataException("Lift failed");
                        SaveSolution(path, new(47, 0, -1, 0, 0, "analytical", 0, Array.ConvertAll(proof, x => x / (double)Scale)), proof);
                        exact++;
                    }
                }
                return status;
            }
            for (int size = Math.Min(8, pairs.Length); size >= (pairs.Length <= 8 ? pairs.Length : keep); size--)
            {
                var group = bySize[size] = new();
                for (int mask = (1 << size) - 1; mask < 1 << pairs.Length; mask++)
                {
                    if (BitOperations.PopCount((uint)mask) != size)
                        continue;
                    string result = Test(mask);
                    counts[result] = counts.GetValueOrDefault(result) + 1;
                    group[result] = group.GetValueOrDefault(result) + 1;
                }
            }
            reports[idx] = new
            {
                idx,
                seed.Id,
                p,
                axis = h,
                dimensions,
                counts,
                unresolved,
                left,
                compatible,
                both,
                rankCuts,
                spanCuts,
                polynomials = calls,
                splitChecks,
                splitCuts,
                bySize,
                modular,
                exact
            };
            lock (sync)
            {
                total += counts.Values.Sum();
                open += unresolved.Count;
                hits += modular;
                lifts += exact;
                checkedLines += left;
                polynomials += calls;
                if (pairs.Length > 8)
                    Console.WriteLine($"{idx} F{p} axis {h} {JsonSerializer.Serialize(counts)}");
            }
        });
        var report = new
        {
            keep,
            total,
            excluded = total - open - hits,
            open,
            hits,
            lifts,
            polynomials,
            checkedLines,
            seconds = clock.Elapsed.TotalSeconds,
            reports
        };
        Program.Save(Path.Combine(output, "summary.json"), report);
        Console.WriteLine($"{total} masks, {open} open, {hits} modular, {lifts} exact, {clock.Elapsed.TotalSeconds:F2}s");
    }
}
