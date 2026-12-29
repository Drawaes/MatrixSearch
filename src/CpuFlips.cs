using System.Diagnostics;
using System.Text.Json;

internal static class CpuFlips
{
    private static int[][] Factors(Term term) => [term.U, term.V, term.W];
    private static bool Equal(Term first, Term second) => first.U.SequenceEqual(second.U) && first.V.SequenceEqual(second.V) && first.W.SequenceEqual(second.W);
    private static Term Rotate(Term term) => new(term.V, term.W, term.U);
    private static Scheme Schoolbook(int side)
    {
        List<Term> terms = [];
        for (int row = 0; row < side; row++)
            for (int inner = 0; inner < side; inner++)
                for (int column = 0; column < side; column++)
                {
                    int[] left = new int[side * side], right = new int[side * side], output = new int[side * side];
                    left[row * side + inner] = right[inner * side + column] = output[column * side + row] = 1;
                    terms.Add(new(left, right, output));
                }
        return new(side, "schoolbook cyclic reference", terms.ToArray());
    }

    internal static void Run()
    {
        Scheme imported = JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText("results/imported-schemes.json"))![0];
        List<object> results = [];
        foreach (Scheme initial in new[] { imported, Schoolbook(3) })
            foreach (bool cyclic in new[] { false, true })
                foreach (bool matched in new[] { false, true })
                {
                    if (cyclic && initial.Origin != "schoolbook cyclic reference")
                        continue;
                    List<double> times = [];
                    long legal = 0, proposals = 0, overlapRejected = 0;
                    Scheme best = initial;
                    for (int seed = -3; seed < 16; seed++)
                    {
                        Random random = new(20261211 + seed);
                        List<Term> terms = initial.Terms.ToList();
                        Stopwatch timer = Stopwatch.StartNew();
                        for (int step = 0; step < 4096; step++)
                        {
                            if (seed >= 0)
                                proposals++;
                            int first = random.Next(terms.Count), second = random.Next(terms.Count), pivot = random.Next(3), sign = random.Next(2) == 0 ? 1 : -1;
                            if (matched)
                            {
                                var groups = terms.Select((term, index) => (term, index)).GroupBy(pair => FlipSearch.Encode(Factors(pair.term)[pivot], true)).Where(group => group.Count() > 1).ToArray();
                                if (groups.Length == 0)
                                    continue;
                                int[] choices = groups[random.Next(groups.Length)].Select(pair => pair.index).ToArray();
                                int selected = random.Next(choices.Length);
                                first = choices[selected];
                                second = choices[(selected + random.Next(1, choices.Length)) % choices.Length];
                            }
                            if (first == second)
                                continue;
                            List<(int First, int Second, int Pivot)> moves = [(first, second, pivot)];
                            if (cyclic)
                            {
                                Term firstTerm = terms[first], secondTerm = terms[second];
                                for (int rotation = 1; rotation < 3; rotation++)
                                {
                                    firstTerm = Rotate(firstTerm);
                                    secondTerm = Rotate(secondTerm);
                                    moves.Add((terms.FindIndex(term => Equal(term, firstTerm)), terms.FindIndex(term => Equal(term, secondTerm)), (pivot + 3 - rotation) % 3));
                                }
                                if (moves.Any(move => move.First < 0 || move.Second < 0) || moves.SelectMany(move => new[] { move.First, move.Second }).Distinct().Count() != 6)
                                {
                                    if (seed >= 0)
                                        overlapRejected++;
                                    continue;
                                }
                            }
                            List<(int Index, Term Term)> replacements = [];
                            bool allowed = true;
                            foreach (var move in moves)
                            {
                                int[][] left = Factors(terms[move.First]), right = Factors(terms[move.Second]);
                                if (!left[move.Pivot].SequenceEqual(right[move.Pivot]))
                                {
                                    allowed = false;
                                    break;
                                }
                                int next = (move.Pivot + 1) % 3, last = (move.Pivot + 2) % 3;
                                int[] changedLeft = left[next].Zip(right[next], (value, other) => value + sign * other).ToArray();
                                int[] changedRight = right[last].Zip(left[last], (value, other) => value - sign * other).ToArray();
                                if (changedLeft.Concat(changedRight).Any(value => Math.Abs(value) > 1))
                                {
                                    allowed = false;
                                    break;
                                }
                                left[next] = changedLeft;
                                right[last] = changedRight;
                                replacements.Add((move.First, new(left[0], left[1], left[2])));
                                replacements.Add((move.Second, new(right[0], right[1], right[2])));
                            }
                            if (!allowed)
                                continue;
                            foreach (var replacement in replacements)
                                terms[replacement.Index] = replacement.Term;
                            terms.RemoveAll(term => !term.U.Any(value => value != 0) || !term.V.Any(value => value != 0) || !term.W.Any(value => value != 0));
                            if (seed >= 0)
                                legal += moves.Count;
                        }
                        if (seed >= 0)
                            times.Add(timer.Elapsed.TotalMilliseconds);
                        Scheme scheme = new(initial.Side, $"CPU cyclic={cyclic} seed={seed}", terms.ToArray());
                        Formulas.Check(scheme);
                        Formulas.TestExecution(scheme);
                        if (scheme.Terms.Length < best.Terms.Length || scheme.Terms.Length == best.Terms.Length && FlipSearch.Additions(scheme) < FlipSearch.Additions(best))
                            best = scheme;
                    }
                    results.Add(new
                    {
                        initial = initial.Origin,
                        initialRank = initial.Terms.Length,
                        cyclic,
                        matched,
                        stepsPerSeed = 4096,
                        seeds = 16,
                        warmups = 3,
                        proposals,
                        legalMoves = legal,
                        overlapRejected,
                        milliseconds = times,
                        bestRank = best.Terms.Length,
                        bestAdditions = FlipSearch.Additions(best),
                        coefficientBound = 1,
                        temporaryRankIncrease = false,
                        verified = true
                    });
                }
        Program.Save("results/cpu-flip-benchmarks.json", results);
        Console.WriteLine(JsonSerializer.Serialize(results, Program.Json));
    }
}
