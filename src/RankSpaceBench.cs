using System.Diagnostics;

internal static partial class RankGpu
{
    private static int[] BenchTensor(int[] f, int p)
    {
        int[] tensor = new int[512];
        for (int t = 0; t < f.Length; t += 24)
            for (int n = 0; n < 512; n++)
                tensor[n] = (tensor[n] + f[t + n / 64] * f[t + 8 + n / 8 % 8] * f[t + 16 + n % 8]) % p;
        return tensor;
    }

    // Independent basis shears obscure two copies of 2x2 multiplication.
    // Only the scoring code sees the unexpanded product list.
    private static (int[] Tensor, int[] Reference, int[] Expanded) Disguised(int rank, int p, Random rng)
    {
        int[][] forms = [
            [1,0,0,1, 1,0,0,1, 1,0,0,1],[0,0,1,1, 1,0,0,0, 0,0,1,-1],
            [1,0,0,0, 0,1,0,-1, 0,1,0,1],[0,0,0,1, -1,0,1,0, 1,0,1,0],
            [1,1,0,0, 0,0,0,1, -1,1,0,0],[-1,0,1,0, 1,1,0,0, 0,0,0,1],
            [0,1,0,-1, 0,0,1,1, 1,0,0,0]];
        var terms = new List<int[]>();
        for (int t = 0; t < rank; t++)
        {
            int[] term = new int[24];
            if (rank == 8)
                term[t] = term[t + 8] = term[t + 16] = 1;
            else if (t == 14)
                term[1] = term[12] = term[19] = 1;
            else
                for (int j = 0; j < 12; j++)
                    term[j / 4 * 8 + t / 7 * 4 + j % 4] = Mod(forms[t % 7][j], p);
            terms.Add(term);
        }
        for (int a = 0; a < 3; a++)
            for (int h = 0; h < 32; h++)
            {
                int i = rng.Next(8), j = (i + rng.Next(1, 8)) % 8, scale = rng.Next(1, p);
                foreach (var term in terms)
                    term[8 * a + i] = (term[8 * a + i] + scale * term[8 * a + j]) % p;
            }
        int[] reference = terms.SelectMany(t => t).ToArray();
        while (terms.Count < 16)
        {
            int k = rng.Next(terms.Count), axis = rng.Next(3) * 8;
            var term = terms[k];
            var a = term.ToArray();
            var b = term.ToArray();
            for (int i = axis; i < axis + 8; i++)
            {
                a[i] = rng.Next(p);
                b[i] = Mod(term[i] - a[i], p);
            }
            if (!a.AsSpan(axis, 8).ContainsAnyExcept(0) || !b.AsSpan(axis, 8).ContainsAnyExcept(0))
                continue;
            terms[k] = a;
            terms.Add(b);
        }
        int[] tensor = BenchTensor(reference, p);
        var shuffled = terms.ToArray();
        rng.Shuffle(shuffled);
        var expanded = shuffled.SelectMany(x => x).ToArray();
        if (!BenchTensor(expanded, p).SequenceEqual(tensor))
            throw new InvalidDataException("Invalid benchmark expansion");
        return (tensor, reference, expanded);
    }

    private static string ProductSignature(int[] factors, int p)
    {
        // Individual product tensors ignore leg rescaling and term order.
        return string.Join("/", factors.Chunk(24).Select(t => Convert.ToHexString(
            Array.ConvertAll(BenchTensor(t, p), z => (byte)z))).Order());
    }

    private static void CheckSpaceKernels()
    {
        if (!RigidSpaces.Value.All(ok => ok))
            throw new InvalidOperationException("Unexpected reference span");
        foreach (var problem in SpaceProblems.Value)
        {
            var result = InspectSpaces(problem, [new(problem.Original, [], 0)], 16)[0];
            if (result.Factors == null || CoreErrors(result.Factors, problem.P) != 0)
                throw new InvalidOperationException("Reference pair solve failed");
        }
        foreach (int p in new[] { 3, 5 })
        {
            var control = FieldControl(p);
            if (!ConfinedPairs(control[..360], p))
                throw new InvalidOperationException("Confined deletion undetected");
            for (int seed = 0; seed < 32; seed++)
                if (CoreErrors(ExpandFieldTerms(control, p, new Random(seed)), p) != 0)
                    throw new InvalidOperationException("Expansion changed the tensor");
            var stats = new CoreBlockStats();
            foreach (int[] indices in new[] { new[] { 0, 1, 2 }, new[] { 6, 7, 8 } })
            {
                var triple = indices.SelectMany(i => control[(24 * i)..(24 * i + 24)]).ToArray();
                if (!RejectTriple(triple, p, ref stats) || !RejectTriple(triple, p, ref stats))
                    throw new InvalidOperationException("Missing triple bound");
            }
            if (stats.Cached != 2 || stats.Equality != 1 || stats.Exterior != 1)
                throw new InvalidOperationException("Wrong cut reason");
            for (int i = 0; i < 16; i++)
            {
                int[] f = Enumerable.Range(0, 12).SelectMany(j => control.Chunk(24).ElementAt((i + j) % 16)).ToArray();
                var (rank, space) = RankCoreCut.Test(BenchTensor(f, p), p);
                if (rank > 420 || rank == 420 && space < 12)
                    throw new InvalidOperationException("Known twelve rejected");
            }
            // A fixed left vector and eight independent right vectors require
            // eight output basis pairs for the same projective direction.
            var sameLeft = new int[192];
            for (int i = 0; i < 8; i++)
                sameLeft[i * 24 + i] = sameLeft[i * 24 + 8] = sameLeft[i * 24 + 16 + i] = 1;
            var problem = MakeSpaceProblem(BenchTensor(sameLeft, p), sameLeft, p, 0);
            var fit = InspectSpaces(problem, [new(problem.Original, [], 0)], 8)[0];
            if (fit.Count != 8 || fit.Factors == null || !BenchTensor(fit.Factors, p).SequenceEqual(BenchTensor(sameLeft, p)))
                throw new InvalidOperationException("Nullspace multiplicity lost");
        }
    }

    public static void SpaceBenchmark()
    {
        CheckSpaceKernels();
        const int trials = 12;
        Console.WriteLine("prime,products,route,cases,recovered,changedProducts,beatBestDeletion,meanMs,meanMsToRecovery");
        foreach (int p in new[] { 3, 5 })
            foreach (int rank in new[] { 8, 14, 15 })
                foreach (string method in new[] { "target-only", "expanded-space", "mixed-expansion", "coordinate", "coordinated" })
                {
                    // The coordinate kernels have exactly fifteen slots.
                    if (rank != 15 && method is "coordinate" or "coordinated")
                        continue;
                    int exact = 0, different = 0, escapes = 0;
                    double total = 0, successful = 0;
                    for (int run = 0; run < trials; run++)
                    {
                        var rng = new Random(37331 + rank * 100 + p * 1000 + run);
                        var (target, reference, expanded) = Disguised(rank, p, rng);
                        int baseline = expanded.Chunk(24).Min(t => BenchTensor(t, p).Count(x => x != 0));
                        string signature = ProductSignature(reference, p);
                        int[]? answer = null;
                        int best = 512;
                        var timer = Stopwatch.StartNew();
                        if (method is "coordinate" or "coordinated")
                        {
                            float[] packed = new float[2904], seeds = new float[360 * 1024], scores = new float[1024];
                            for (int i = 0; i < 384; i++)
                                packed[i] = expanded[i];
                            for (int i = 0; i < 7; i++)
                            {
                                var terms = expanded.Chunk(24).ToArray();
                                rng.Shuffle(terms);
                                var f = terms.Take(15).SelectMany(t => t).ToArray();
                                for (int j = 0; j < 360; j++)
                                    packed[384 + 360 * i + j] = f[j];
                            }
                            CoreKernel(seeds, Array.ConvertAll(target, x => (float)x), scores, p, 16, (uint)rng.Next(1, int.MaxValue),
                                packed, method == "coordinate" ? 0 : -1);
                            best = (int)scores.Min();
                            int at = Array.IndexOf(scores, 0f);
                            if (at >= 0)
                                answer = Array.ConvertAll(seeds[(360 * at)..(360 * at + 360)], x => (int)x);
                        }
                        else
                            for (int a = 0; a < 3 && answer == null; a++)
                            {
                                bool blind = method == "target-only";
                                var problem = MakeSpaceProblem(target, blind ? [] : expanded, p, a);
                                var batch = Enumerable.Range(0, 16).Select(i => method == "mixed-expansion"
                                    ? ExpandedSpace(problem, expanded, rank, rng)
                                    : ProposeSpace(problem, rank, [], blind ? (i % 2 == 0 ? 1 : 4) : 0, rng)).ToArray();
                                var fits = InspectSpaces(problem, batch, rank);
                                answer = fits.FirstOrDefault(t => t.Factors != null)?.Factors;
                            }
                        double ms = timer.Elapsed.TotalMilliseconds;
                        total += ms;
                        if (answer != null)
                        {
                            if (answer.Length > rank * 24 || !BenchTensor(answer, p).SequenceEqual(target))
                                throw new InvalidOperationException("Incorrect benchmark identity");
                            exact++;
                            successful += ms;
                            best = 0;
                            if (ProductSignature(answer, p) != signature)
                                different++;
                        }
                        if (best < baseline)
                            escapes++;
                    }
                    string time = exact == 0 ? "" : (successful / exact).ToString("F3", System.Globalization.CultureInfo.InvariantCulture);
                    Console.WriteLine(FormattableString.Invariant($"{p},{rank},{method},{trials},{exact},{different},{escapes},{total / trials:F3},{time}"));
                    if (rank == 8 && method == "target-only" && exact != trials)
                        throw new InvalidOperationException("Diagonal recovery failed");
                }
    }
}
