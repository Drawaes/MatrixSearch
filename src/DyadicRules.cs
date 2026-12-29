using System.Numerics;

internal record DyadicTerm(int[] U, int[] V, int[] W)
{
    internal int[] Factor(int leg) => leg switch { 0 => U, 1 => V, 2 => W, _ => throw new ArgumentOutOfRangeException(nameof(leg)) };
    internal DyadicTerm WithFactor(int leg, int[] values) => leg switch { 0 => this with { U = values }, 1 => this with { V = values }, 2 => this with { W = values }, _ => throw new ArgumentOutOfRangeException(nameof(leg)) };
    internal string Key => string.Join(',', U) + ":" + string.Join(',', V) + ":" + string.Join(',', W);
    internal bool IsZero => U.All(value => value == 0) || V.All(value => value == 0) || W.All(value => value == 0);
}

internal record DyadicMove(string Kind, int Leg, int OtherLeg, long Numerator, long Denominator, DyadicTerm[] Before, DyadicTerm[] After)
{
    internal DyadicMove Inverse() => Kind switch
    {
        "split" => this with { Kind = "merge", Before = After, After = Before },
        "merge" => this with { Kind = "split", Before = After, After = Before },
        "scale" => this with { Numerator = Denominator, Denominator = Numerator, Before = After, After = Before },
        "flip" => this with { Numerator = -Numerator, Before = After, After = Before },
        "drop-zero" => this with { Kind = "insert-zero", Before = After, After = Before },
        "insert-zero" => this with { Kind = "drop-zero", Before = After, After = Before },
        _ => throw new InvalidOperationException("Unknown dyadic move")
    };
}

internal record DyadicBounds(int MaximumTerms = 8192, int MaximumMagnitude = 64, int MaximumDenominator = 512);

internal static class DyadicRules
{
    internal const int Grid = 512;

    internal static DyadicTerm Convert(Term term) => new(term.U.Select(value => checked(value * Grid)).ToArray(),
        term.V.Select(value => checked(value * Grid)).ToArray(),
        term.W.Select(value => checked(value * Grid)).ToArray());

    private static int Divide(long value, long divisor)
    {
        if (divisor == 0 || value % divisor != 0)
            throw new InvalidOperationException("Move leaves the exact dyadic grid");
        return checked((int)(value / divisor));
    }

    internal static DyadicMove Split(DyadicTerm term, int leg, int[] part)
    {
        if (part.Length != term.Factor(leg).Length)
            throw new InvalidOperationException("Split dimension mismatch");
        int[] rest = term.Factor(leg).Zip(part, (value, component) => checked(value - component)).ToArray();
        return new("split", leg, 0, 0, 1, [term], [term.WithFactor(leg, part), term.WithFactor(leg, rest)]);
    }

    internal static DyadicMove Merge(DyadicTerm first, DyadicTerm second, int leg) => new("merge", leg, 0, 0, 1, [first, second],
        [first.WithFactor(leg, first.Factor(leg).Zip(second.Factor(leg), (left, right) => checked(left + right)).ToArray())]);

    internal static DyadicMove Scale(DyadicTerm term, int leg, int otherLeg, long numerator, long denominator)
    {
        if (leg == otherLeg || numerator == 0 || denominator == 0)
            throw new InvalidOperationException("Invalid rescaling");
        DyadicTerm result = term.WithFactor(leg, term.Factor(leg).Select(value => Divide(checked(value * numerator), denominator)).ToArray());
        result = result.WithFactor(otherLeg, term.Factor(otherLeg).Select(value => Divide(checked(value * denominator), numerator)).ToArray());
        return new("scale", leg, otherLeg, numerator, denominator, [term], [result]);
    }

    internal static DyadicMove Flip(DyadicTerm first, DyadicTerm second, int leg, long numerator, long denominator)
    {
        int inputLeg = (leg + 1) % 3, outputLeg = (leg + 2) % 3;
        int[] input = first.Factor(inputLeg).Zip(second.Factor(inputLeg), (left, right) => checked(left + Divide(checked(right * numerator), denominator))).ToArray();
        int[] output = second.Factor(outputLeg).Zip(first.Factor(outputLeg), (left, right) => checked(left - Divide(checked(right * numerator), denominator))).ToArray();
        return new("flip", leg, 0, numerator, denominator, [first, second], [first.WithFactor(inputLeg, input), second.WithFactor(outputLeg, output)]);
    }

    internal static void Validate(DyadicMove move)
    {
        bool Same(DyadicTerm left, DyadicTerm right) => left.Key == right.Key;
        switch (move.Kind)
        {
            case "split":
                if (move.Before.Length != 1 || move.After.Length != 2)
                    throw new InvalidOperationException("Invalid split arity");
                DyadicMove merged = Merge(move.After[0], move.After[1], move.Leg);
                for (int leg = 0; leg < 3; leg++)
                    if (leg != move.Leg && !move.After[0].Factor(leg).SequenceEqual(move.After[1].Factor(leg)))
                        throw new InvalidOperationException("Split changed a shared factor");
                if (!Same(move.Before[0], merged.After[0]))
                    throw new InvalidOperationException("Invalid factor split");
                break;
            case "merge":
                Validate(move.Inverse());
                break;
            case "scale":
                if (move.Before.Length != 1 || move.After.Length != 1 || !Same(Scale(move.Before[0], move.Leg, move.OtherLeg, move.Numerator, move.Denominator).After[0], move.After[0]))
                    throw new InvalidOperationException("Invalid rescaling");
                break;
            case "flip":
                if (move.Before.Length != 2 || move.After.Length != 2 || !move.Before[0].Factor(move.Leg).SequenceEqual(move.Before[1].Factor(move.Leg)))
                    throw new InvalidOperationException("Flip needs a shared factor");
                DyadicMove expected = Flip(move.Before[0], move.Before[1], move.Leg, move.Numerator, move.Denominator);
                if (!Same(expected.After[0], move.After[0]) || !Same(expected.After[1], move.After[1]))
                    throw new InvalidOperationException("Invalid weighted flip");
                break;
            case "drop-zero":
                if (move.Before.Length != 1 || move.After.Length != 0 || !move.Before[0].IsZero)
                    throw new InvalidOperationException("Dropping a nonzero term");
                break;
            case "insert-zero":
                Validate(move.Inverse());
                break;
            default:
                throw new InvalidOperationException("Unknown dyadic rule");
        }
    }

    internal static void Check(DyadicTerm[] terms, int side)
    {
        int[] target = Formulas.Target(side);
        BigInteger[] actual = Tensor(terms, side * side);
        BigInteger scale = BigInteger.Pow(Grid, 3);
        for (int index = 0; index < target.Length; index++)
            if (actual[index] != target[index] * scale)
                throw new InvalidOperationException($"Dyadic tensor mismatch at {index}");
    }

    internal static void CheckIdentity(DyadicMove move, int dimension)
    {
        if (!Tensor(move.Before, dimension).SequenceEqual(Tensor(move.After, dimension)))
            throw new InvalidOperationException("Move changed the tensor");
    }

    private static BigInteger[] Tensor(DyadicTerm[] terms, int dimension)
    {
        BigInteger[] result = new BigInteger[dimension * dimension * dimension];
        foreach (DyadicTerm term in terms)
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
                            result[(left * dimension + right) * dimension + output] += product * term.W[output];
                }
            }
        return result;
    }
}

internal sealed class DyadicState
{
    private readonly Dictionary<string, (DyadicTerm Term, int Count)> terms = [];
    private readonly DyadicBounds bounds;
    private readonly int dimension;
    internal int Count { get; private set; }
    internal int PeakTerms { get; private set; }
    internal int PeakUnits { get; private set; }
    internal int PeakDenominator { get; private set; } = 1;
    internal DyadicTerm[] Snapshot => terms.Values.SelectMany(entry => Enumerable.Repeat(entry.Term, entry.Count)).ToArray();

    internal DyadicState(DyadicTerm[] initial, int side, DyadicBounds? limits = null)
    {
        bounds = limits ?? new();
        dimension = side * side;
        if (bounds.MaximumMagnitude < 1 || bounds.MaximumMagnitude > 64 || bounds.MaximumTerms < 1 || bounds.MaximumTerms > 8192 || initial.Length > bounds.MaximumTerms || bounds.MaximumDenominator < 1 || bounds.MaximumDenominator > DyadicRules.Grid || (bounds.MaximumDenominator & (bounds.MaximumDenominator - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(limits));
        foreach (DyadicTerm term in initial)
        {
            Inspect(term);
            Insert(term);
        }
        PeakTerms = Count;
    }

    private void Inspect(DyadicTerm term, bool record = false)
    {
        for (int leg = 0; leg < 3; leg++)
        {
            if (term.Factor(leg).Length != dimension)
                throw new InvalidOperationException("Factor dimension mismatch");
            foreach (int value in term.Factor(leg))
            {
                long magnitude = Math.Abs((long)value);
                if (magnitude > bounds.MaximumMagnitude * DyadicRules.Grid)
                    throw new InvalidOperationException("Coefficient magnitude bound exceeded");
                if (record)
                    PeakUnits = Math.Max(PeakUnits, (int)magnitude);
                int denominator = DyadicRules.Grid, numerator = value;
                while (denominator > 1 && numerator % 2 == 0)
                {
                    denominator /= 2;
                    numerator /= 2;
                }
                if (denominator > bounds.MaximumDenominator)
                    throw new InvalidOperationException("Coefficient denominator bound exceeded");
                if (record)
                    PeakDenominator = Math.Max(PeakDenominator, denominator);
            }
        }
    }

    private void Insert(DyadicTerm term)
    {
        Inspect(term, true);
        string key = term.Key;
        terms.TryGetValue(key, out var entry);
        terms[key] = (term, entry.Count + 1);
        Count++;
    }

    internal void Apply(DyadicMove move, bool auditTensor = false)
    {
        if (Count - move.Before.Length + move.After.Length > bounds.MaximumTerms)
            throw new InvalidOperationException("Temporary term bound exceeded");
        foreach (DyadicTerm term in move.Before.Concat(move.After))
            Inspect(term);
        DyadicRules.Validate(move);
        if (auditTensor)
            DyadicRules.CheckIdentity(move, dimension);
        foreach (var group in move.Before.GroupBy(term => term.Key))
            if (!terms.TryGetValue(group.Key, out var entry) || entry.Count < group.Count())
                throw new InvalidOperationException("Move consumes missing terms");
        foreach (DyadicTerm term in move.Before)
        {
            string key = term.Key;
            var entry = terms[key];
            if (entry.Count == 1)
                terms.Remove(key);
            else
                terms[key] = (entry.Term, entry.Count - 1);
            Count--;
        }
        foreach (DyadicTerm term in move.After)
            Insert(term);
        PeakTerms = Math.Max(PeakTerms, Count);
    }
}
