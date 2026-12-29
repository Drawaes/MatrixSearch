using System.Diagnostics;
using System.Text.Json;

internal static class DyadicSearch
{
    internal static void Run(string[] args)
    {
        int steps = 256, seed = 20261211;
        string directory = "results/dyadic-search";
        for (int index = 1; index < args.Length; index++)
        {
            if (args[index] == "--steps")
                steps = int.Parse(args[++index]);
            else if (args[index] == "--seed")
                seed = int.Parse(args[++index]);
            else if (args[index] == "--output")
                directory = args[++index];
            else
                throw new ArgumentException($"Unknown dyadic search option {args[index]}");
        }
        if (steps < 0 || steps > 100000)
            throw new ArgumentOutOfRangeException(nameof(args));
        directory = Path.GetFullPath(directory);
        Directory.CreateDirectory(directory);
        using FileStream runLock = new(Path.Combine(directory, "run.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        if (File.Exists(Path.Combine(directory, "settings.json")))
            throw new InvalidOperationException("Use a fresh dyadic search output directory");
        DyadicTerm[] initial = DyadicReachability.StartingFormula(), best = initial;
        DyadicRules.Check(initial, 4);
        DyadicState state = new(initial, 4);
        Random random = new(seed);
        List<DyadicMove> accepted = [];
        Dictionary<string, int> moveCounts = [];
        int attempted = 0, rejected = 0, bestPrefix = 0;
        bool cancelled = false;
        Console.CancelKeyPress += (_, eventArgs) =>
{
    eventArgs.Cancel = true;
    cancelled = true;
};
        long Score(DyadicTerm[] terms) => terms.Length * 1000000L + terms.Sum(term => term.U.Count(value => value != 0) + term.V.Count(value => value != 0) + term.W.Count(value => value != 0));
        long bestScore = Score(best);
        Stopwatch timer = Stopwatch.StartNew();
        Program.Save(Path.Combine(directory, "settings.json"), new
        {
            version = 1,
            seed,
            steps,
            bounds = new DyadicBounds(),
            grid = DyadicRules.Grid,
            backend = "exact CPU reference",
            initialRank = initial.Length,
            classification = "blind heuristic walk from integer rank 49; no known rank-48 seed; no discovery-time guarantee"
        });
        for (; attempted < steps && !cancelled; attempted++)
        {
            DyadicTerm[] current = state.Snapshot;
            DyadicMove? proposal;
            try
            { proposal = Propose(current, random); }
            catch (InvalidOperationException)
            {
                rejected++;
                continue;
            }
            if (proposal == null)
            {
                rejected++;
                continue;
            }
            try
            { state.Apply(proposal); }
            catch (InvalidOperationException)
            {
                rejected++;
                continue;
            }
            accepted.Add(proposal);
            moveCounts[proposal.Kind] = moveCounts.GetValueOrDefault(proposal.Kind) + 1;
            DyadicTerm[] candidate = state.Snapshot.Where(term => !term.IsZero).ToArray();
            long score = Score(candidate);
            if (score < bestScore)
            {
                DyadicRules.Check(candidate, 4);
                best = candidate;
                bestScore = score;
                bestPrefix = accepted.Count;
            }
        }
        DyadicTerm[] final = state.Snapshot;
        DyadicRules.Check(final, 4);
        DyadicRules.Check(best, 4);
        DyadicCertificate certificate = new(1, 4, DyadicRules.Grid, new(), initial, final, accepted.ToArray());
        DyadicReachability.Replay(certificate, true);
        string path = Path.Combine(directory, "certificate.json");
        File.WriteAllText(path + ".tmp", JsonSerializer.Serialize(certificate));
        File.Move(path + ".tmp", path, true);
        Program.Save(Path.Combine(directory, "best.json"),
            DyadicReachability.Export(best, $"CPU dyadic walk seed={seed}; accepted prefix={bestPrefix}; zero terms omitted"));
        Program.Save(Path.Combine(directory, "status.json"), new
        {
            phase = cancelled ? "stopped" : "completed",
            attempted,
            accepted = accepted.Count,
            rejected,
            moveCounts,
            bestRank = best.Length,
            finalTerms = final.Length,
            peakTerms = state.PeakTerms,
            maximumAbsoluteCoefficient = state.PeakUnits / (double)DyadicRules.Grid,
            maximumDenominator = state.PeakDenominator,
            seconds = timer.Elapsed.TotalSeconds,
            scope = "CPU reference walk using reversible dyadic rules; accepts legal temporary worsening; finite random budget is not exhaustive"
        });
        Console.WriteLine($"Dyadic CPU walk: {attempted} proposals, {accepted.Count} legal moves, best rank {best.Length}, final {final.Length} terms, exact replay passed");
    }

    private static DyadicMove? Propose(DyadicTerm[] terms, Random random)
    {
        if (terms.Length == 0)
            return null;
        DyadicTerm first = terms[random.Next(terms.Length)];
        int leg = random.Next(3), kind = random.Next(6);
        bool broad = random.Next(100) == 0;
        int limit = 64 * DyadicRules.Grid;
        int[] Vector() => Enumerable.Range(0, 16).Select(_ => random.Next(-limit, limit + 1)).ToArray();
        if (first.IsZero)
            return new("drop-zero", 0, 0, 0, 1, [first], []);
        if (kind == 0)
        {
            int[] part;
            if (broad)
                part = Vector();
            else if (random.Next(2) == 0 && first.Factor(leg).All(value => value % 2 == 0))
                part = first.Factor(leg).Select(value => value / 2).ToArray();
            else
            {
                part = new int[16];
                int coordinate = random.Next(16);
                part[coordinate] = random.Next(2) == 0 ? first.Factor(leg)[coordinate] : random.Next(-8, 9) * (DyadicRules.Grid / 8);
            }
            return DyadicRules.Split(first, leg, part);
        }
        if (kind == 1)
        {
            int numerator = broad ? random.Next(1, 513) : 1 << random.Next(4);
            int denominator = broad ? random.Next(1, 513) : 1 << random.Next(4);
            if (random.Next(2) == 0)
                numerator = -numerator;
            return DyadicRules.Scale(first, leg, (leg + 1 + random.Next(2)) % 3, numerator, denominator);
        }
        if (kind == 5)
        {
            if (!broad)
                return null;
            DyadicTerm zero = new DyadicTerm(Vector(), Vector(), Vector()).WithFactor(leg, new int[16]);
            return new("insert-zero", 0, 0, 0, 1, [], [zero]);
        }
        DyadicTerm[] partners = terms.Where(term => !ReferenceEquals(first, term) && (kind == 2
            ? Enumerable.Range(0, 3).All(index => index == leg || first.Factor(index).SequenceEqual(term.Factor(index)))
            : first.Factor(leg).SequenceEqual(term.Factor(leg)))).ToArray();
        if (partners.Length == 0)
            return null;
        DyadicTerm second = partners[random.Next(partners.Length)];
        if (kind == 2)
        {
            if (Enumerable.Range(0, 3).Any(index => index != leg && !first.Factor(index).SequenceEqual(second.Factor(index))))
                return null;
            return DyadicRules.Merge(first, second, leg);
        }
        if (!first.Factor(leg).SequenceEqual(second.Factor(leg)))
            return null;
        int parameter = random.Next(2) == 0 ? 1 : -1;
        return DyadicRules.Flip(first, second, leg, parameter * (1 << random.Next(4)), 1 << random.Next(4));
    }
}
