using System.Diagnostics;
using System.Numerics;
using System.Text;
using System.Text.Json;

internal record Term(int[] U, int[] V, int[] W);
internal record Scheme(int Side, string Origin, Term[] Terms);
internal record Orbit(int[] Indices, int[] Tensor, ulong Hash);

internal static class Formulas
{
    internal static void Run(string[] args)
    {
        Stopwatch watch = Stopwatch.StartNew();
        List<int[]> factors = [];
        for (int first = 0; first < 4; first++)
        {
            int[] factor = new int[4];
            factor[first] = 1;
            factors.Add(factor);
            for (int second = first + 1; second < 4; second++)
                foreach (int sign in new[] { 1, -1 })
                {
                    factor = new int[4];
                    factor[first] = 1;
                    factor[second] = sign;
                    factors.Add(factor);
                }
        }
        ulong[] weights = new ulong[64];
        ulong state = 0x3141592653589793;
        for (int index = 0; index < weights.Length; index++)
        {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            weights[index] = state;
        }
        ulong Hash(int[] tensor)
        {
            ulong hash = 0;
            for (int index = 0; index < 64; index++)
                hash += unchecked((ulong)(long)tensor[index] * weights[index]);
            return hash;
        }
        List<Orbit> singles = [], triples = [];
        for (int first = 0; first < 16; first++)
            for (int second = 0; second < 16; second++)
                for (int third = 0; third < 16; third++)
                {
                    int code = first * 256 + second * 16 + third;
                    if (code > second * 256 + third * 16 + first || code > third * 256 + first * 16 + second)
                        continue;
                    int[] indices = first == second && second == third ? [first, second, third] : [first, second, third, second, third, first, third, first, second];
                    int[] tensor = new int[64];
                    for (int offset = 0; offset < indices.Length; offset += 3)
                        for (int left = 0; left < 4; left++)
                            for (int right = 0; right < 4; right++)
                                for (int output = 0; output < 4; output++)
                                    tensor[left * 16 + right * 4 + output] += factors[indices[offset]][left] * factors[indices[offset + 1]][right] * factors[indices[offset + 2]][output];
                    (indices.Length == 3 ? singles : triples).Add(new(indices, tensor, Hash(tensor)));
                }
        if (singles.Count != 16 || triples.Count != 1360)
            throw new InvalidOperationException("Orbit coverage");
        int[] target = Target(2);
        ulong targetHash = Hash(target);
        Dictionary<ulong, List<(int Index, int Sign)>> lookup = new();
        for (int index = 0; index < triples.Count; index++)
            foreach (int sign in new[] { 1, -1 })
            {
                ulong hash = unchecked((ulong)(long)sign * triples[index].Hash);
                if (!lookup.TryGetValue(hash, out var bucket))
                    lookup[hash] = bucket = [];
                bucket.Add((index, sign));
            }
        List<Scheme> solutions = [];
        HashSet<string> keys = [];
        void Accept(List<(Orbit Orbit, int Sign)> selected)
        {
            int[] tensor = new int[64];
            foreach (var (orbit, sign) in selected)
                for (int index = 0; index < tensor.Length; index++)
                    tensor[index] += sign * orbit.Tensor[index];
            if (!tensor.SequenceEqual(target))
                return;
            List<Term> terms = [];
            foreach (var (orbit, sign) in selected)
                for (int offset = 0; offset < orbit.Indices.Length; offset += 3)
                    terms.Add(new(factors[orbit.Indices[offset]].Select(value => sign * value).ToArray(), factors[orbit.Indices[offset + 1]], factors[orbit.Indices[offset + 2]]));
            string key = string.Join(';', terms.Select(term => JsonSerializer.Serialize(term)).Order());
            if (keys.Add(key))
            {
                Scheme scheme = new(2, "rediscovered cyclic signed rank-seven", terms.ToArray());
                Check(scheme);
                solutions.Add(scheme);
            }
        }
        foreach (Orbit single in singles)
            foreach (int singleSign in new[] { 1, -1 })
                for (int tripleIndex = 0; tripleIndex < triples.Count; tripleIndex++)
                    foreach (int tripleSign in new[] { 1, -1 })
                    {
                        ulong residual = unchecked(targetHash - (ulong)(long)singleSign * single.Hash - (ulong)(long)tripleSign * triples[tripleIndex].Hash);
                        if (lookup.TryGetValue(residual, out var matches))
                            foreach (var match in matches)
                                if (match.Index > tripleIndex)
                                    Accept([(single, singleSign), (triples[tripleIndex], tripleSign), (triples[match.Index], match.Sign)]);
                    }
        for (int first = 0; first < 13; first++)
            for (int second = first + 1; second < 14; second++)
                for (int third = second + 1; third < 15; third++)
                    for (int fourth = third + 1; fourth < 16; fourth++)
                        for (int mask = 0; mask < 16; mask++)
                        {
                            int[] indices = [first, second, third, fourth];
                            ulong residual = targetHash;
                            List<(Orbit Orbit, int Sign)> selected = [];
                            for (int slot = 0; slot < 4; slot++)
                            {
                                int sign = (mask & (1 << slot)) == 0 ? 1 : -1;
                                selected.Add((singles[indices[slot]], sign));
                                residual = unchecked(residual - (ulong)(long)sign * singles[indices[slot]].Hash);
                            }
                            if (lookup.TryGetValue(residual, out var matches))
                                foreach (var match in matches)
                                    Accept([.. selected, (triples[match.Index], match.Sign)]);
                        }
        if (solutions.Count != 2)
            throw new InvalidOperationException($"Expected two rank-seven solutions, found {solutions.Count}");
        Scheme corrupt = solutions[0] with { Terms = solutions[0].Terms.Select((term, index) => index == 0 ? term with { U = term.U.Select(value => -value).ToArray() } : term).ToArray() };
        bool rejected = false;
        try
        { Check(corrupt); }
        catch (InvalidOperationException) { rejected = true; }
        if (!rejected)
            throw new InvalidOperationException("Corrupted sign accepted");
        foreach (Scheme scheme in solutions)
            TestExecution(scheme);
        Program.Save("results/rank-seven.json", solutions);
        Program.Save("results/formula-regression.json", new
        {
            singletonOrbits = singles.Count,
            tripleOrbits = triples.Count,
            solutions = solutions.Count,
            corruptedSignRejected = rejected,
            sevenSingletonCase = "excluded: sum of symmetric cubes is fully symmetric, while tr(ABZ) is not",
            seconds = watch.Elapsed.TotalSeconds
        });
        Generate(solutions[0], "src/GeneratedRankSeven.cs", "GeneratedRankSeven");
        List<Scheme> imported = [];
        foreach (string path in new[] { "upstream/schemes/schemes/results/naive_addition_reduced_ZT/3x3x3_m23_c88_ZT.json", "upstream/schemes/schemes/known/a_60_addition/3x3x3_m23_additions60_ZT.json", "upstream/schemes/schemes/known/alpha_tensor/4x4x4_m49_ZT.json", "upstream/schemes/schemes/results/ZT/4x4x4_m49_ZT.json" })
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
            JsonElement root = document.RootElement;
            if (root.GetProperty("z2").GetBoolean())
                throw new InvalidOperationException("GF(2) scheme needs a rational lift");
            int side = root.GetProperty("n")[0].GetInt32();
            int[][] Read(string name) => root.GetProperty(name).EnumerateArray().Select(row => row.EnumerateArray().Select(value => value.GetInt32()).ToArray()).ToArray();
            int[][] left = Read("u"), right = Read("v"), output = Read("w");
            Scheme scheme = new(side, path, Enumerable.Range(0, left.Length).Select(index => new Term(left[index], right[index], output[index])).ToArray());
            Check(scheme);
            TestExecution(scheme);
            imported.Add(scheme);
        }
        Program.Save("results/imported-schemes.json", imported);
        Generate(imported.First(scheme => scheme.Side == 3), "src/GeneratedSide3.cs", "GeneratedSide3");
        Generate(imported.First(scheme => scheme.Side == 4), "src/GeneratedSide4.cs", "GeneratedSide4");
        Console.WriteLine($"Recovered {solutions.Count} exact rational rank-seven formulas in {watch.Elapsed.TotalSeconds:F3}s");
    }

    internal static int[] Target(int side)
    {
        int dimension = side * side;
        int[] target = new int[dimension * dimension * dimension];
        for (int row = 0; row < side; row++)
            for (int inner = 0; inner < side; inner++)
                for (int column = 0; column < side; column++)
                    target[(row * side + inner) * dimension * dimension + (inner * side + column) * dimension + column * side + row] = 1;
        return target;
    }

    internal static void Check(Scheme scheme)
    {
        int dimension = scheme.Side * scheme.Side;
        int[] target = Target(scheme.Side);
        foreach (int prime in new[] { 1000003, 1000033 })
        {
            long[] evaluations = new long[dimension * 3];
            for (int index = 0; index < evaluations.Length; index++)
                evaluations[index] = (7919L * (index + 1) * (index + 3) + prime / 7) % prime;
            long actual = 0, expected = 0;
            foreach (Term term in scheme.Terms)
            {
                long left = 0, right = 0, output = 0;
                for (int index = 0; index < dimension; index++)
                {
                    left += term.U[index] * evaluations[index];
                    right += term.V[index] * evaluations[index + dimension];
                    output += term.W[index] * evaluations[index + 2 * dimension];
                }
                actual = (actual + (left % prime) * (right % prime) % prime * (output % prime)) % prime;
            }
            for (int left = 0; left < dimension; left++)
                for (int right = 0; right < dimension; right++)
                    for (int output = 0; output < dimension; output++)
                        if (target[(left * dimension + right) * dimension + output] != 0)
                            expected = (expected + evaluations[left] * evaluations[right + dimension] % prime * evaluations[output + 2 * dimension]) % prime;
            if ((actual - expected) % prime != 0)
                throw new InvalidOperationException("Modular fingerprint mismatch");
        }
        BigInteger[] actualCoefficients = new BigInteger[target.Length];
        foreach (Term term in scheme.Terms)
            for (int left = 0; left < dimension; left++)
            {
                if (term.U[left] == 0)
                    continue;
                for (int right = 0; right < dimension; right++)
                {
                    if (term.V[right] == 0)
                        continue;
                    BigInteger product = (BigInteger)term.U[left] * term.V[right];
                    for (int output = 0; output < dimension; output++)
                        if (term.W[output] != 0)
                            actualCoefficients[(left * dimension + right) * dimension + output] += product * term.W[output];
                }
            }
        for (int index = 0; index < target.Length; index++)
            if (actualCoefficients[index] != target[index])
                throw new InvalidOperationException("Exact tensor coefficient mismatch");
    }

    internal static void TestExecution(Scheme scheme)
    {
        Random random = new(20261211);
        for (int trial = 0; trial < 100; trial++)
        {
            int dimension = scheme.Side * scheme.Side;
            long[] left = Enumerable.Range(0, dimension).Select(_ => (long)random.Next(-10, 11)).ToArray();
            long[] right = Enumerable.Range(0, dimension).Select(_ => (long)random.Next(-10, 11)).ToArray();
            if (trial % 5 == 0)
                for (int index = 0; index < dimension; index++)
                    left[index] = index / scheme.Side == index % scheme.Side ? 1 : 0;
            if (trial % 5 == 1)
                for (int index = 1; index < dimension; index++)
                    left[index] = 0;
            long[] output = new long[dimension];
            foreach (Term term in scheme.Terms)
            {
                long first = 0, second = 0;
                for (int index = 0; index < dimension; index++)
                {
                    first += term.U[index] * left[index];
                    second += term.V[index] * right[index];
                }
                for (int row = 0; row < scheme.Side; row++)
                    for (int column = 0; column < scheme.Side; column++)
                        output[row * scheme.Side + column] += first * second * term.W[column * scheme.Side + row];
            }
            for (int row = 0; row < scheme.Side; row++)
                for (int column = 0; column < scheme.Side; column++)
                {
                    long expected = 0;
                    for (int inner = 0; inner < scheme.Side; inner++)
                        expected += left[row * scheme.Side + inner] * right[inner * scheme.Side + column];
                    if (output[row * scheme.Side + column] != expected)
                        throw new InvalidOperationException("Execution mismatch");
                }
        }
    }

    internal static int Generate(Scheme scheme, string path, string className, bool write = true)
    {
        StringBuilder source = new($"internal static class {className}\n{{\n    internal static void Multiply(ReadOnlySpan<long> left, ReadOnlySpan<long> right, Span<long> output)\n    {{\n");
        int additions = 0, sharedSums = 0;
        string[] Schedule(int[][] rows, Func<int, string> variable, string prefix)
        {
            List<Dictionary<int, int>> forms = rows.Select(row => row.Select((value, index) => (value, index)).Where(pair => pair.value != 0).ToDictionary(pair => pair.index, pair => pair.value)).ToList();
            int original = rows[0].Length, next = original;
            string Reference(int index) => index < original ? variable(index) : $"{prefix}{index}";
            while (true)
            {
                Dictionary<(int First, int Second, int Sign), int> frequencies = [];
                foreach (var form in forms)
                {
                    int[] indices = form.Where(pair => Math.Abs(pair.Value) == 1).Select(pair => pair.Key).Order().ToArray();
                    for (int first = 0; first < indices.Length; first++)
                        for (int second = first + 1; second < indices.Length; second++)
                        {
                            var key = (indices[first], indices[second], form[indices[first]] * form[indices[second]]);
                            frequencies[key] = frequencies.GetValueOrDefault(key) + 1;
                        }
                }
                if (frequencies.Count == 0)
                    break;
                var best = frequencies.OrderByDescending(pair => pair.Value).ThenBy(pair => pair.Key).First();
                if (best.Value < 2)
                    break;
                var (firstIndex, secondIndex, sign) = best.Key;
                if (write)
                    source.AppendLine($"        long {prefix}{next} = {Reference(firstIndex)} {(sign == 1 ? "+" : "-")} {Reference(secondIndex)};");
                sharedSums++;
                additions++;
                foreach (var form in forms)
                    if (form.TryGetValue(firstIndex, out int firstCoefficient) && Math.Abs(firstCoefficient) == 1 && form.TryGetValue(secondIndex, out int secondCoefficient) && secondCoefficient == firstCoefficient * sign)
                    {
                        form.Remove(firstIndex);
                        form.Remove(secondIndex);
                        form[next] = firstCoefficient;
                    }
                next++;
            }
            additions += forms.Sum(form => Math.Max(0, form.Count - 1));
            if (!write)
                return new string[rows.Length];
            return forms.Select(form => form.Count == 0 ? "0L" : string.Join(" + ",
                form.OrderBy(pair => pair.Key).Select(pair => pair.Value == 1 ? Reference(pair.Key) : pair.Value == -1 ? $"(-{Reference(pair.Key)})" : $"({pair.Value}L * {Reference(pair.Key)})"))).ToArray();
        }
        string[] leftForms = Schedule(scheme.Terms.Select(term => term.U).ToArray(), index => $"left[{index}]", "leftSum");
        string[] rightForms = Schedule(scheme.Terms.Select(term => term.V).ToArray(), index => $"right[{index}]", "rightSum");
        if (write)
            for (int index = 0; index < scheme.Terms.Length; index++)
                source.AppendLine($"        long product{index} = ({leftForms[index]}) * ({rightForms[index]});");
        int[][] outputForms = Enumerable.Range(0, scheme.Side * scheme.Side).Select(index => scheme.Terms.Select(term => term.W[index % scheme.Side * scheme.Side + index / scheme.Side]).ToArray()).ToArray();
        string[] outputExpressions = Schedule(outputForms, index => $"product{index}", "outputSum");
        if (write)
            for (int row = 0; row < scheme.Side; row++)
                for (int column = 0; column < scheme.Side; column++)
                    source.AppendLine($"        output[{row * scheme.Side + column}] = {outputExpressions[row * scheme.Side + column]};");
        source.AppendLine("    }\n}");
        if (write)
        {
            File.WriteAllText(path, source.ToString());
            Program.Save($"results/{className}-cost.json",
                new
                {
                    side = scheme.Side,
                    rank = scheme.Terms.Length,
                    additions,
                    sharedSums,
                    maximumCoefficient = scheme.Terms.Max(term => term.U.Concat(term.V).Concat(term.W).Max(Math.Abs)),
                    integerArithmetic = "Int64; caller must avoid overflow"
                });
        }
        return additions;
    }
}
