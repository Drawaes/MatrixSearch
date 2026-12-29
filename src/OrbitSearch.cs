using System.Diagnostics;
using System.Text.Json;

internal static class OrbitSearch
{
    private static readonly int[][] Generators =
    [
        [2,-1,-4,-3, -1,2,-4,3, -2,-1,4,-3],
        [1,-2,-4,-3, 1,2,-3,4, 1,2,-3,4],
        [2,1,-4,3, -2,1,-3,4, -2,1,-3,4],
        [2,1,3,-4, 1,-2,3,4, 1,-2,3,-4]
    ];

    private static int[] Compose(int[] outer, int[] inner)
    {
        int[] result = new int[12];
        for (int start = 0; start < 12; start += 4)
        {
            for (int index = start; index < start + 4; index++)
                result[index] = Math.Sign(inner[index]) * outer[start + Math.Abs(inner[index]) - 1];
            if (result[start] < 0)
                for (int index = start; index < start + 4; index++)
                    result[index] *= -1;
        }
        return result;
    }

    private static int[] Action(int[] element)
    {
        int[] map = new int[48];
        for (int index = 0; index < 48; index++)
        {
            int leg = index / 16;
            int row = element[4 * leg + index / 4 % 4], column = element[4 * ((leg + 1) % 3) + index % 4];
            map[index] = Math.Sign(row * column) * (16 * leg + 4 * (Math.Abs(row) - 1) + Math.Abs(column));
        }
        return map;
    }

    private static int[][] Closure()
    {
        List<int[]> group = [[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]];
        for (int index = 0; index < group.Count; index++)
            foreach (int[] generator in Generators)
            {
                int[] product = Compose(generator, group[index]);
                if (!group.Any(item => item.SequenceEqual(product)))
                    group.Add(product);
                if (group.Count > 32)
                    throw new InvalidOperationException("Unexpected symmetry group");
            }
        if (group.Count != 32)
            throw new InvalidOperationException("Incomplete symmetry group");
        return group.ToArray();
    }

    private static readonly int[][] Group = Closure();
    private static readonly int[][] Actions = Group.Select(Action).ToArray();
    private static readonly int[] Target = Formulas.Target(4);
    private static readonly int[] Rows = Representatives();

    private static int[] Representatives()
    {
        bool[] visited = new bool[4096];
        List<int> rows = [];
        for (int index = 0; index < 4096; index++)
        {
            if (visited[index])
                continue;
            bool forcedZero = false;
            foreach (int[] map in Actions)
            {
                int left = map[index / 256], right = map[16 + index / 16 % 16], output = map[32 + index % 16];
                int image = (Math.Abs(left) - 1) * 256 + (Math.Abs(right) - 17) * 16 + Math.Abs(output) - 33;
                int sign = Math.Sign(left * right * output);
                if (Target[image] != sign * Target[index])
                    throw new InvalidOperationException("Action changes product");
                if (image == index && sign < 0)
                    forcedZero = true;
                visited[image] = true;
            }
            if (!forcedZero)
                rows.Add(index);
        }
        return rows.ToArray();
    }

    private readonly record struct Monomial(int Left, int Right, int Output, int Weight);
    private sealed class Model
    {
        private readonly int[] mapIndices = new int[48];
        private readonly int variables;
        private readonly Monomial[][] equations;
        private readonly int[] cosets;

        internal Model(int stabilizer, int signs)
        {
            int[] action = Actions[stabilizer];
            int count = 24;
            for (int index = 0; index < 48; index++)
            {
                int partner = Math.Abs(action[index]) - 1;
                int sign = Math.Sign(action[index]) * ((signs & (1 << (index / 16))) == 0 ? 1 : -1);
                if (partner < index || (partner == index && sign < 0))
                    continue;
                mapIndices[index] = ++count;
                mapIndices[partner] = sign * count;
            }
            variables = count;
            cosets = Enumerable.Range(0, 32).Where(index =>
            {
                int[] paired = Compose(Group[stabilizer], Group[index]);
                return Array.FindIndex(Group, item => item.SequenceEqual(paired)) > index;
            }).ToArray();
            if (cosets.Length != 16)
                throw new InvalidOperationException("Invalid cosets");
            equations = Rows.Select(row =>
            {
                List<Monomial> terms = [];
                foreach (int[] map in Actions)
                {
                    int left = map[row / 256], right = map[16 + row / 16 % 16], output = map[32 + row % 16];
                    int sign = Math.Sign(left * right * output);
                    left = Math.Abs(left) - 1;
                    right = Math.Abs(right) - 1;
                    output = Math.Abs(output) - 1;
                    terms.Add(new(left, right, output, sign));
                }
                foreach (int coset in cosets)
                {
                    int[] map = Actions[coset];
                    int left = map[row / 256], right = map[16 + row / 16 % 16], output = map[32 + row % 16];
                    int sign = Math.Sign(left * right * output);
                    left = mapIndices[Math.Abs(left) - 1];
                    right = mapIndices[Math.Abs(right) - 1];
                    output = mapIndices[Math.Abs(output) - 1];
                    int ExpandedIndex(int variable) => 48 + (Math.Abs(variable) - 1 - 24);
                    if (left * right * output != 0)
                        terms.Add(new(ExpandedIndex(left), ExpandedIndex(right), ExpandedIndex(output), sign * Math.Sign(left * right * output)));
                }
                return terms.GroupBy(term => (term.Left, term.Right, term.Output))
                    .Select(group => group.First() with { Weight = group.Sum(term => term.Weight) }).Where(term => term.Weight != 0).ToArray();
            }).ToArray();
        }

        private double Evaluate(double[] values, double[] residual, double[]? jacobian)
        {
            Span<double> expanded = stackalloc double[96];
            for (int index = 0; index < 48; index++)
            {
                int start = index / 16 * 8;
                expanded[index] = values[start + index / 4 % 4] * values[start + 4 + index % 4];
            }
            values.AsSpan(24).CopyTo(expanded[48..]);
            double loss = 0;
            Span<double> gradient = stackalloc double[96];
            for (int row = 0; row < Rows.Length; row++)
            {
                double error = -Target[Rows[row]];
                gradient.Clear();
                foreach (Monomial term in equations[row])
                {
                    double left = expanded[term.Left], right = expanded[term.Right], output = expanded[term.Output];
                    double product = term.Weight * left * right;
                    error += product * output;
                    if (jacobian == null)
                        continue;
                    gradient[term.Left] += term.Weight * right * output;
                    gradient[term.Right] += term.Weight * left * output;
                    gradient[term.Output] += product;
                }
                loss += error * error;
                residual[row] = error;
                if (jacobian == null)
                    continue;
                Span<double> derivatives = jacobian.AsSpan(row * variables, variables);
                derivatives[..24].Clear();
                gradient.Slice(48, variables - 24).CopyTo(derivatives[24..]);
                for (int index = 0; index < 48; index++)
                {
                    int start = index / 16 * 8;
                    int first = start + index / 4 % 4, second = start + 4 + index % 4;
                    derivatives[first] += gradient[index] * values[second];
                    derivatives[second] += gradient[index] * values[first];
                }
            }
            return loss;
        }

        internal DyadicTerm[]? Reconstruct(double[] values)
        {
            double[] scales = new double[12];
            for (int block = 0; block < 6; block++)
            {
                int start = block / 2 * 8 + block % 2 * 2;
                double peak = Math.Max(Math.Abs(values[start]), Math.Abs(values[start + 1]));
                if (peak < 1e-8)
                    return null;
                scales[2 * block] = scales[2 * block + 1] = 1 / peak;
            }
            List<DyadicTerm> result = [];
            foreach (bool small in new[] { false, true })
            {
                double[] factors = new double[48];
                for (int index = 0; index < 48; index++)
                {
                    int leg = index / 16, row = index / 4 % 4, column = index % 4;
                    double coefficient = small
                        ? mapIndices[index] == 0 ? 0 : Math.Sign(mapIndices[index]) * values[Math.Abs(mapIndices[index]) - 1]
                        : values[leg * 8 + row] * values[leg * 8 + 4 + column];
                    factors[index] = coefficient * scales[leg * 4 + row] / scales[(leg + 1) % 3 * 4 + column];
                }
                double left = factors.Take(16).Max(Math.Abs), right = factors.Skip(16).Take(16).Max(Math.Abs);
                if (left < 1e-8 || right < 1e-8)
                    return null;
                double[] normalization = [1 / left, 1 / right, left * right];
                int[] seed = new int[48];
                for (int index = 0; index < 48; index++)
                {
                    double scaled = factors[index] * normalization[index / 16] * DyadicRules.Grid;
                    if (!double.IsFinite(scaled) || Math.Abs(scaled) > 32768.001 || Math.Abs(scaled - Math.Round(scaled)) > .001)
                        return null;
                    seed[index] = (int)Math.Round(scaled);
                }
                foreach (int coset in small ? cosets : Enumerable.Range(0, 32))
                {
                    int[] term = Actions[coset].Select(value => Math.Sign(value) * seed[Math.Abs(value) - 1]).ToArray();
                    result.Add(new(term[..16], term[16..32], term[32..]));
                }
            }
            DyadicTerm[] terms = result.ToArray();
            if (terms.Any(term => term.IsZero))
                return null;
            DyadicRules.Check(terms, 4);
            return terms;
        }

        internal void CheckJacobian()
        {
            Random random = new(5678);
            double[] point = Enumerable.Range(0, variables).Select(_ => random.NextDouble() - .5).ToArray();
            double[] direction = Enumerable.Range(0, variables).Select(_ => random.NextDouble() - .5).ToArray();
            double[] jacobian = new double[Rows.Length * variables], plus = new double[Rows.Length], minus = new double[Rows.Length];
            Evaluate(point, plus, jacobian);
            const double delta = 1e-5;
            Evaluate(point.Zip(direction, (value, shift) => value + delta * shift).ToArray(), plus, null);
            Evaluate(point.Zip(direction, (value, shift) => value - delta * shift).ToArray(), minus, null);
            for (int row = 0; row < Rows.Length; row++)
            {
                double derivative = 0;
                for (int column = 0; column < variables; column++)
                    derivative += jacobian[row * variables + column] * direction[column];
                double difference = (plus[row] - minus[row]) / (2 * delta);
                if (!(Math.Abs(difference - derivative) < 1e-7))
                    throw new InvalidOperationException("Orbit Jacobian mismatch");
            }
        }

        internal (double Loss, double[] Values) Optimize(int seed)
        {
            Random random = new(seed);
            int size = variables;
            double[] values = Enumerable.Range(0, size).Select(index => (random.NextDouble() - .5) * (index < 24 ? 1.6 : 1.0)).ToArray();
            double[] candidate = new double[size], residual = new double[Rows.Length], jacobian = new double[Rows.Length * size];
            double[] normal = new double[size * size], step = new double[size];
            double damping = .05;
            for (int iteration = 0; iteration < 100; iteration++)
            {
                double loss = Evaluate(values, residual, jacobian);
                if (loss < 1e-22)
                    break;
                Array.Clear(normal);
                Array.Clear(step);
                for (int row = 0; row < Rows.Length; row++)
                    for (int column = 0; column < size; column++)
                    {
                        double slope = jacobian[row * size + column];
                        if (slope == 0)
                            continue;
                        step[column] -= slope * residual[row];
                        for (int other = 0; other <= column; other++)
                            normal[column * size + other] += slope * jacobian[row * size + other];
                    }
                for (int column = 0; column < size; column++)
                    normal[column * size + column] += damping;
                Solve(normal, step);
                for (int index = 0; index < size; index++)
                    candidate[index] = values[index] + step[index];
                if (Evaluate(candidate, residual, null) < loss)
                {
                    (values, candidate) = (candidate, values);
                    damping = Math.Max(1e-12, damping * .4);
                }
                else
                    damping *= 5;
                if (damping > 1e8)
                    break;
            }
            return (Evaluate(values, residual, null), values);
        }

        private static void Solve(double[] matrix, double[] rhs)
        {
            int size = rhs.Length;
            for (int row = 0; row < size; row++)
            {
                for (int column = 0; column <= row; column++)
                {
                    double value = matrix[row * size + column];
                    for (int offset = 0; offset < column; offset++)
                        value -= matrix[row * size + offset] * matrix[column * size + offset];
                    matrix[row * size + column] = column == row ? Math.Sqrt(value) : value / matrix[column * size + column];
                }
                for (int column = 0; column < row; column++)
                    rhs[row] -= matrix[row * size + column] * rhs[column];
                rhs[row] /= matrix[row * size + row];
            }
            for (int row = size - 1; row >= 0; row--)
            {
                for (int column = row + 1; column < size; column++)
                    rhs[row] -= matrix[column * size + row] * rhs[column];
                rhs[row] /= matrix[row * size + row];
            }
        }
    }

    internal static DyadicTerm[] Read(string path)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement root = document.RootElement;
        if (root.GetProperty("Side").GetInt32() != 4 || root.GetProperty("Terms").GetArrayLength() != 48)
            throw new InvalidDataException("Expected 48 terms for a 4x4 product");
        int Parse(JsonElement entry)
        {
            string[] parts = entry.GetString()!.Split('/');
            int divisor = parts.Length > 1 ? int.Parse(parts[1]) : 1;
            if (parts.Length > 2 || divisor <= 0 || DyadicRules.Grid % divisor != 0)
                throw new InvalidDataException("Invalid dyadic weight");
            return checked(int.Parse(parts[0]) * (DyadicRules.Grid / divisor));
        }
        int[] Factor(JsonElement element, string name) => element.GetProperty(name).EnumerateArray().Select(Parse).ToArray();
        DyadicTerm[] result = root.GetProperty("Terms").EnumerateArray().Select(element =>
            new DyadicTerm(Factor(element, "U"), Factor(element, "V"), Factor(element, "W"))).ToArray();
        _ = new DyadicState(result, 4);
        if (result.Any(term => term.IsZero))
            throw new InvalidDataException("Zero term in recovered formula");
        DyadicRules.Check(result, 4);
        return result;
    }

    private record Hit(int Stabilizer, int Signs, int Seed, double ResidualSquared, DyadicTerm[] Terms);

    internal static void Run(string[] args)
    {
        int trials = 24, seed = 1234;
        string directory = "results/orbit-search";
        for (int index = 1; index < args.Length; index += 2)
        {
            if (index + 1 >= args.Length)
                throw new ArgumentException("Missing orbit-search option value");
            switch (args[index])
            {
                case "--trials":
                    trials = int.Parse(args[index + 1]);
                    break;
                case "--seed":
                    seed = int.Parse(args[index + 1]);
                    break;
                case "--output":
                    directory = args[index + 1];
                    break;
                default:
                    throw new ArgumentException($"Unknown orbit-search option {args[index]}");
            }
        }
        if (trials is < 1 or > 10000 || seed < 0 || seed > int.MaxValue - trials)
            throw new ArgumentOutOfRangeException(nameof(args));
        Directory.CreateDirectory(directory);
        if (Directory.EnumerateFileSystemEntries(directory).Any())
            throw new InvalidOperationException("Use a fresh orbit-search output directory");
        using FileStream runLock = new(Path.Combine(directory, "run.lock"), FileMode.CreateNew, FileAccess.Write, FileShare.None);
        Stopwatch timer = Stopwatch.StartNew();
        var models = (from index in Enumerable.Range(1, 31)
                      where Compose(Group[index], Group[index]).SequenceEqual(Group[0])
                      where Actions[index].Select((value, position) => Actions[index][Math.Abs(value) - 1] * Math.Sign(value) == position + 1).All(valid => valid)
                      from signs in new[] { 0, 3, 5, 6 }
                      select (index, signs, model: new Model(index, signs))).ToArray();
        if (models.Length != 52 || Rows.Length != 128)
            throw new InvalidOperationException("Symmetry coverage mismatch");
        Hit?[] hits = new Hit?[models.Length];
        int[] attempts = new int[models.Length];
        long firstHit = long.MaxValue;
        Parallel.For(0, models.Length, new ParallelOptions { MaxDegreeOfParallelism = 16 }, index =>
        {
            var entry = models[index];
            entry.model.CheckJacobian();
            for (int attempt = 0; attempt < trials; attempt++)
            {
                attempts[index]++;
                var result = entry.model.Optimize(seed + attempt);
                if (!(result.Loss < 1e-16))
                    continue;
                DyadicTerm[]? solution = entry.model.Reconstruct(result.Values);
                if (solution == null)
                    continue;
                Interlocked.CompareExchange(ref firstHit, timer.ElapsedMilliseconds, long.MaxValue);
                hits[index] = new(entry.index, entry.signs, seed + attempt, result.Loss, solution);
                break;
            }
        });
        Hit[] verified = hits.OfType<Hit>().ToArray();
        if (verified.Length == 0)
            throw new InvalidOperationException("No exact formula in the requested trials");
        double solveSeconds = timer.Elapsed.TotalSeconds;
        foreach (Hit hit in verified)
        {
            string name = $"improvement-{hit.Stabilizer}-{hit.Signs}.json";
            Program.Save(Path.Combine(directory, name),
                DyadicReachability.Export(hit.Terms, $"Symmetry search, stabilizer {hit.Stabilizer}, signs {hit.Signs}, seed {hit.Seed}"));
        }
        Hit source = verified.MinBy(hit => DyadicGpu.Pack(hit.Terms).Count(value => value != 0))!;
        OrbitBasis.Result best = OrbitBasis.Minimize(source.Terms);
        Program.Save(Path.Combine(directory, "best.json"),
            DyadicReachability.Export(best.Terms, "Exact rational 4x4 symmetry search with bounded basis optimization"));
        if (!DyadicGpu.Equal(Read(Path.Combine(directory, "best.json")), best.Terms))
            throw new InvalidOperationException("Orbit export mismatch");
        double searchSeconds = timer.Elapsed.TotalSeconds;
        DyadicGpuSearch.Verify(directory);
        Program.Save(Path.Combine(directory, "report.json"), new
        {
            seed,
            trials,
            models = models.Length,
            attempts = attempts.Sum(),
            equations = Rows.Length,
            groupSize = Group.Length,
            firstVerifiedMilliseconds = firstHit,
            solveSeconds,
            searchSeconds,
            totalSeconds = timer.Elapsed.TotalSeconds,
            solutions = verified.Select(hit => new { hit.Stabilizer, hit.Signs, hit.Seed, hit.ResidualSquared }),
            basisInput = new { source.Stabilizer, source.Signs, source.Seed },
            best.LibrarySize,
            best.TriplesScored,
            basisTriples = (long)best.LibrarySize * best.LibrarySize * best.LibrarySize,
            best.Bases,
            best.Nonzeros,
            rank = best.Terms.Length,
            scope = "Published symmetry and orbit sizes, random coefficients, first exact hit per model. Basis minimum applies to the selected hit and finite library only."
        });
        Console.WriteLine($"{verified.Length} exact hits from {attempts.Sum()} starts, first after {firstHit} ms. Rank {best.Terms.Length}, {best.Nonzeros} nonzeros, {best.LibrarySize} bases, {timer.Elapsed.TotalSeconds:F3}s.");
    }
}
