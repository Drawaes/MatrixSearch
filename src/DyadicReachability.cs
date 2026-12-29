using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;

internal record DyadicCertificate(int Version, int Side, int Grid, DyadicBounds Bounds, DyadicTerm[] Initial, DyadicTerm[] Target, DyadicMove[] Moves);

internal static class DyadicReachability
{
    private const string ReferenceDirectory = "results/dyadic-reference";

    internal static DyadicTerm[] StartingFormula() => JsonSerializer.Deserialize<Scheme[]>(File.ReadAllText("results/imported-schemes.json"))!.First(scheme => scheme.Side == 4 && scheme.Terms.Length == 49).Terms.Select(DyadicRules.Convert).ToArray();

    internal static DyadicTerm[] Reference()
    {
        using JsonDocument provenance = JsonDocument.Parse(File.ReadAllText(Path.Combine(ReferenceDirectory, "provenance.json")));
        foreach (JsonElement file in provenance.RootElement.GetProperty("files").EnumerateArray())
        {
            string path = Path.Combine(ReferenceDirectory, file.GetProperty("name").GetString()!);
            if (Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))) != file.GetProperty("sha256").GetString())
                throw new InvalidOperationException("Reference hash mismatch");
        }
        int[,] Read(string name, int rows, int columns)
        {
            string[] lines = File.ReadAllLines(Path.Combine(ReferenceDirectory, $"4x4x4_48_rational_{name}.sms")).Where(line => !string.IsNullOrWhiteSpace(line) && !line.TrimStart().StartsWith('#')).ToArray();
            string[] header = lines[0].Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (int.Parse(header[0]) != rows || int.Parse(header[1]) != columns)
                throw new InvalidOperationException("Reference shape mismatch");
            int[,] result = new int[rows, columns];
            HashSet<(int, int)> seen = [];
            foreach (string line in lines.Skip(1))
            {
                string[] parts = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
                int row = int.Parse(parts[0]), column = int.Parse(parts[1]);
                if (row == 0 && column == 0)
                    continue;
                if (row < 1 || row > rows || column < 1 || column > columns || !seen.Add((row, column)))
                    throw new InvalidOperationException("Invalid reference coordinate");
                string[] fraction = parts[2].Split('/');
                int numerator = int.Parse(fraction[0]), denominator = fraction.Length == 1 ? 1 : int.Parse(fraction[1]);
                if (denominator <= 0 || 8 % denominator != 0 || Math.Abs(numerator) > denominator)
                    throw new InvalidOperationException("Reference outside endpoint alphabet");
                result[row - 1, column - 1] = checked(numerator * (DyadicRules.Grid / denominator));
            }
            return result;
        }
        int[,] left = Read("L", 48, 16), right = Read("R", 48, 16), output = Read("P", 16, 48);
        DyadicTerm[] target = Enumerable.Range(0, 48).Select(term => new DyadicTerm(
            Enumerable.Range(0, 16).Select(index => left[term, index]).ToArray(),
            Enumerable.Range(0, 16).Select(index => right[term, index]).ToArray(),
            Enumerable.Range(0, 16).Select(index => output[(index % 4) * 4 + index / 4, term]).ToArray())).ToArray();
        DyadicRules.Check(target, 4);
        return target;
    }

    private static (DyadicTerm[] Canonical, DyadicMove[] Moves) Expand(DyadicTerm[] original)
    {
        DyadicState state = new(original, 4);
        List<DyadicMove> moves = [];
        Dictionary<(int, int, int), DyadicTerm> accumulated = [];
        void Apply(DyadicMove move)
        {
            state.Apply(move);
            moves.Add(move);
        }
        void Visit(DyadicTerm term)
        {
            if (term.IsZero)
            {
                Apply(new("drop-zero", 0, 0, 0, 1, [term], []));
                return;
            }
            for (int leg = 0; leg < 3; leg++)
            {
                int[] factor = term.Factor(leg);
                if (factor.Count(value => value != 0) <= 1)
                    continue;
                int coordinate = Array.FindIndex(factor, value => value != 0);
                int[] part = new int[16];
                part[coordinate] = factor[coordinate];
                DyadicMove split = DyadicRules.Split(term, leg, part);
                Apply(split);
                Visit(split.After[0]);
                Visit(split.After[1]);
                return;
            }
            for (int leg = 0; leg < 2; leg++)
            {
                int coefficient = term.Factor(leg).First(value => value != 0);
                if (coefficient == DyadicRules.Grid)
                    continue;
                DyadicMove scale = DyadicRules.Scale(term, leg, 2, DyadicRules.Grid, coefficient);
                Apply(scale);
                term = scale.After[0];
            }
            var key = (Array.FindIndex(term.U, value => value != 0), Array.FindIndex(term.V, value => value != 0), Array.FindIndex(term.W, value => value != 0));
            if (accumulated.TryGetValue(key, out DyadicTerm? previous))
            {
                DyadicMove merge = DyadicRules.Merge(previous, term, 2);
                Apply(merge);
                term = merge.After[0];
                if (term.IsZero)
                {
                    Apply(new("drop-zero", 0, 0, 0, 1, [term], []));
                    accumulated.Remove(key);
                    return;
                }
            }
            accumulated[key] = term;
        }
        foreach (DyadicTerm term in original)
            Visit(term);
        DyadicTerm[] canonical = state.Snapshot.OrderBy(term => term.Key, StringComparer.Ordinal).ToArray();
        DyadicRules.Check(canonical, 4);
        if (canonical.Length != 64)
            throw new InvalidOperationException("Expansion did not reach schoolbook form");
        return (canonical, moves.ToArray());
    }

    internal static void Run()
    {
        Stopwatch timer = Stopwatch.StartNew();
        DyadicTerm[] initial = StartingFormula(), target = Reference();
        DyadicRules.Check(initial, 4);
        var first = Expand(initial);
        var second = Expand(target);
        if (!first.Canonical.Select(term => term.Key).SequenceEqual(second.Canonical.Select(term => term.Key)))
            throw new InvalidOperationException("Canonical tensors differ");
        DyadicMove[] moves = first.Moves.Concat(second.Moves.Reverse().Select(move => move.Inverse())).ToArray();
        DyadicCertificate certificate = new(1, 4, DyadicRules.Grid, new(4096, 2, 8), initial, target, moves);
        DyadicState replay = Replay(certificate, true);
        string directory = "results/dyadic-reachability";
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, "certificate.json");
        File.WriteAllText(path + ".tmp", JsonSerializer.Serialize(certificate));
        File.Move(path + ".tmp", path, true);
        Program.Save(Path.Combine(directory, "target.json"), Export(target, "published rational rank-48 reference; imported, not discovered"));
        Program.Save(Path.Combine(directory, "report.json"), new
        {
            verified = true,
            initialRank = initial.Length,
            targetRank = target.Length,
            moves = moves.Length,
            peakTerms = replay.PeakTerms,
            maximumAbsoluteCoefficient = replay.PeakUnits / (double)DyadicRules.Grid,
            maximumDenominator = replay.PeakDenominator,
            bounds = certificate.Bounds,
            endpointDenominator = 8,
            moveCounts = moves.GroupBy(move => move.Kind).ToDictionary(group => group.Key, group => group.Count()),
            certificateSha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))),
            seconds = timer.Elapsed.TotalSeconds,
            classification = "target-informed exact reachability certificate under expanded CPU rules; not blind rediscovery or a GPU performance result",
            gpuCompatible = replay.PeakTerms <= 64 && replay.PeakDenominator == 1,
            sourceSha256 = Directory.EnumerateFiles("src", "Dyadic*.cs").ToDictionary(file => file, file => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(file))))
        });
        Console.WriteLine($"Verified 49 -> 48 path: {moves.Length} moves, peak {replay.PeakTerms} terms, |coefficient| <= {replay.PeakUnits / (double)DyadicRules.Grid}, denominators <= {replay.PeakDenominator}; {timer.Elapsed.TotalSeconds:F2}s");
    }

    internal static DyadicState Replay(DyadicCertificate certificate, bool auditTensor)
    {
        if (certificate.Version != 1 || certificate.Grid != DyadicRules.Grid || certificate.Side != 4)
            throw new InvalidOperationException("Unsupported certificate");
        DyadicRules.Check(certificate.Initial, certificate.Side);
        DyadicState state = new(certificate.Initial, certificate.Side, certificate.Bounds);
        foreach (DyadicMove move in certificate.Moves)
            state.Apply(move, auditTensor);
        if (!state.Snapshot.Select(term => term.Key).Order(StringComparer.Ordinal).SequenceEqual(certificate.Target.Select(term => term.Key).Order(StringComparer.Ordinal)))
            throw new InvalidOperationException("Reachability endpoint mismatch");
        DyadicRules.Check(state.Snapshot, certificate.Side);
        return state;
    }

    internal static object Export(DyadicTerm[] terms, string origin)
    {
        string Fraction(int value)
        {
            int denominator = DyadicRules.Grid;
            while (denominator > 1 && value % 2 == 0)
            {
                value /= 2;
                denominator /= 2;
            }
            return denominator == 1 ? value.ToString() : $"{value}/{denominator}";
        }
        return new
        {
            Side = 4,
            Origin = origin,
            Terms = terms.Select(term => new { U = term.U.Select(Fraction).ToArray(), V = term.V.Select(Fraction).ToArray(), W = term.W.Select(Fraction).ToArray() }).ToArray()
        };
    }

    internal static void Test()
    {
        int[] Basis(int coordinate)
        {
            int[] result = new int[16];
            result[coordinate] = DyadicRules.Grid;
            return result;
        }
        DyadicTerm first = new(Basis(0), Basis(1), Basis(2)), second = new(Basis(0), Basis(3), Basis(4));
        void RoundTrip(DyadicMove move)
        {
            DyadicState state = new(move.Before, 4);
            state.Apply(move, true);
            state.Apply(move.Inverse(), true);
            if (!state.Snapshot.Select(term => term.Key).Order().SequenceEqual(move.Before.Select(term => term.Key).Order()))
                throw new InvalidOperationException("Dyadic inverse failed");
        }
        for (int leg = 0; leg < 3; leg++)
            foreach (int numerator in new[] { -8, -4, -2, -1, 1, 2, 4, 8 })
                foreach (int denominator in new[] { 1, 2, 4, 8 })
                    RoundTrip(DyadicRules.Flip(first, first.WithFactor((leg + 1) % 3, Basis(3)).WithFactor((leg + 2) % 3, Basis(4)), leg, numerator, denominator));
        RoundTrip(DyadicRules.Scale(first, 0, 2, 1, 2));
        RoundTrip(DyadicRules.Scale(first, 0, 2, -2, 1));
        RoundTrip(DyadicRules.Scale(first with { U = first.U.Select(value => value * 3 / 8).ToArray() }, 0, 2, 8, 3));
        RoundTrip(DyadicRules.Split(first, 0, first.U.Select(value => value / 2).ToArray()));
        RoundTrip(new("drop-zero", 0, 0, 0, 1, [first with { W = new int[16] }], []));
        void Reject(Action action)
        {
            bool rejected = false;
            try
            { action(); }
            catch (InvalidOperationException) { rejected = true; }
            if (!rejected)
                throw new InvalidOperationException("Invalid dyadic operation accepted");
        }
        DyadicMove flip = DyadicRules.Flip(first, second, 0, 1, 2);
        if (!flip.After.SelectMany(term => term.U.Concat(term.V).Concat(term.W)).Any(value => value % DyadicRules.Grid != 0))
            throw new InvalidOperationException("Move did not introduce fractions");
        int[] corrupt = (int[])flip.After[0].V.Clone();
        corrupt[1]++;
        Reject(() => new DyadicState([first, second], 4).Apply(flip with { After = [flip.After[0] with { V = corrupt }, flip.After[1]] }, true));
        Reject(() => new DyadicState([first], 4).Apply(flip));
        Reject(() => new DyadicState([first], 4, new(1)).Apply(DyadicRules.Split(first, 0, first.U.Select(value => value / 2).ToArray())));
        Reject(() => new DyadicState([first], 4, new(4, 1)).Apply(DyadicRules.Scale(first, 0, 2, 2, 1)));
        Reject(() => new DyadicState([first], 4, new(4, 64, 1)).Apply(DyadicRules.Scale(first, 0, 2, 1, 2)));
        Reject(() => DyadicRules.Scale(first with { U = Basis(0).Select(value => value / DyadicRules.Grid).ToArray() }, 0, 2, 1, 2));
        DyadicTerm[] reference = Reference();
        int[] changed = (int[])reference[0].U.Clone();
        changed[0] += DyadicRules.Grid;
        Reject(() => DyadicRules.Check([reference[0] with { U = changed }, .. reference.Skip(1)], 4));
        Console.WriteLine("Dyadic move identities, inverses, fractional generation, bounds, corruption and rank-48 reference tests passed");
    }
}
