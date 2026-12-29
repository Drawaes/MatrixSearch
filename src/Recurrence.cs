using System.Diagnostics;
using System.Numerics;

internal readonly record struct Matrix2(BigInteger First, BigInteger Second, BigInteger Third, BigInteger Fourth)
{
    public static Matrix2 operator *(Matrix2 left, Matrix2 right) => new(
        left.First * right.First + left.Second * right.Third, left.First * right.Second + left.Second * right.Fourth,
        left.Third * right.First + left.Fourth * right.Third, left.Third * right.Second + left.Fourth * right.Fourth);
}

internal static class Recurrence
{
    private static readonly Dictionary<(int Arity, int Count), (Matrix2 Power, BigInteger Denominator)> Powers = new();

    internal static (BigInteger Lower, BigInteger Upper, BigInteger Denominator, BigInteger PrefixFirst, BigInteger PrefixSecond) Bound(int arity, int length, int ramp, int[] sequence)
    {
        BigInteger first = ramp, second = ramp;
        foreach (int variable in sequence.Reverse())
            (first, second) = Program.Step(first, second, variable);
        int exact = Math.Min(length, 32 * arity);
        for (int stage = 0; stage < exact; stage++)
            (first, second) = Program.Step(first, second, arity);
        if (length == exact)
            return (first + second - 1, first + second - 1, BigInteger.One, first, second);
        int remaining = length - exact;
        if (!Powers.TryGetValue((arity, remaining), out var entry))
        {
            Matrix2 result = new(1, 0, 0, 1), power = new(0, arity, arity + 2, 1);
            for (int exponent = remaining; exponent > 0; exponent >>= 1)
            {
                if ((exponent & 1) != 0)
                    result *= power;
                if (exponent > 1)
                    power *= power;
            }
            entry = (result, BigInteger.Pow(arity, remaining));
            if (Powers.Count >= 4096)
                Powers.Clear();
            Powers.Add((arity, remaining), entry);
        }
        BigInteger columnFirst = entry.Power.First + entry.Power.Third;
        BigInteger columnSecond = entry.Power.Second + entry.Power.Fourth;
        BigInteger lower = columnFirst * (3 * first - 1) + columnSecond * (3 * second - 1) - entry.Denominator;
        BigInteger upper = lower + (arity - 1) * (columnFirst + columnSecond - 2 * entry.Denominator);
        return (lower, upper, 3 * entry.Denominator, first, second);
    }

    internal static double LogSide(int arity, int length, int ramp, int[] sequence)
    {
        var bound = Bound(arity, length, ramp, sequence);
        return BigInteger.Log(bound.Lower) - BigInteger.Log(bound.Denominator);
    }

    internal static void Test()
    {
        List<object> measurements = [];
        foreach (int arity in new[] { 4, 6, 9, 14 })
        {
            int length = arity == 4 ? 1240 : 10000;
            List<double> direct = [], cold = [], cached = [];
            var bound = Bound(arity, length, 7, []);
            for (int trial = 0; trial < 12; trial++)
            {
                Stopwatch timer = Stopwatch.StartNew();
                BigInteger exact = Program.Side(arity, length, 7, []);
                double directMs = timer.Elapsed.TotalMilliseconds;
                Powers.Clear();
                timer.Restart();
                bound = Bound(arity, length, 7, []);
                double coldMs = timer.Elapsed.TotalMilliseconds;
                if (bound.Lower > exact * bound.Denominator || bound.Upper < exact * bound.Denominator)
                    throw new InvalidOperationException("Affine enclosure failed");
                timer.Restart();
                for (int repeat = 0; repeat < 100; repeat++)
                    Bound(arity, length, 7, []);
                if (trial >= 3)
                {
                    direct.Add(directMs);
                    cold.Add(coldMs);
                    cached.Add(timer.Elapsed.TotalMilliseconds / 100);
                }
            }
            measurements.Add(new
            {
                arity,
                length,
                warmups = 3,
                trials = 9,
                directMedianMs = Benchmarks.Percentile(direct.ToArray(), .5),
                directP95Ms = Benchmarks.Percentile(direct.ToArray(), .95),
                uncachedBoundMedianMs = Benchmarks.Percentile(cold.ToArray(), .5),
                uncachedBoundP95Ms = Benchmarks.Percentile(cold.ToArray(), .95),
                cachedBoundMedianMs = Benchmarks.Percentile(cached.ToArray(), .5),
                cachedBoundP95Ms = Benchmarks.Percentile(cached.ToArray(), .95),
                relativeWidth = Math.Exp(BigInteger.Log(bound.Upper - bound.Lower) - BigInteger.Log(bound.Lower)),
                exactEnclosed = true
            });
        }
        Random random = new(20261211);
        for (int trial = 0; trial < 128; trial++)
        {
            int arity = random.Next(2, 33), length = random.Next(1, 2001), ramp = random.Next(2, 65);
            int[] sequence = Enumerable.Range(0, random.Next(9)).Select(_ => random.Next(2, 33)).ToArray();
            var bound = Bound(arity, length, ramp, sequence);
            BigInteger exact = Program.Side(arity, length, ramp, sequence);
            if (bound.Lower > exact * bound.Denominator || bound.Upper < exact * bound.Denominator)
                throw new InvalidOperationException("Random affine enclosure failed");
        }
        Program.Save("results/recurrence-performance.json", measurements);
        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(measurements, Program.Json));
    }
}
