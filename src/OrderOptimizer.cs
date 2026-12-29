using System.Diagnostics;

internal readonly record struct PartialOrder(long First, long Second, ulong Code);

internal static class OrderOptimizer
{
    internal static (int[] Sequence, int States) Optimize(int repeatedArity, int length, int ramp, int[] sequence)
    {
        int[] arities = sequence.Order().ToArray();
        List<PartialOrder>?[] frontiers = new List<PartialOrder>?[1 << sequence.Length];
        frontiers[0] = [new(ramp, ramp, 0)];
        int visited = 0;
        for (int mask = 0; mask < frontiers.Length - 1; mask++)
        {
            if (frontiers[mask] == null)
                continue;
            foreach (PartialOrder state in frontiers[mask]!)
                for (int position = 0; position < arities.Length; position++)
                {
                    if ((mask & (1 << position)) != 0 || position > 0 && arities[position] == arities[position - 1] && (mask & (1 << (position - 1))) == 0)
                        continue;
                    int arity = arities[position];
                    long parent = checked((arity + 2) * state.First + state.Second + arity - 2) / arity;
                    PartialOrder next = new(state.Second, parent, (state.Code << 6) | (uint)arity);
                    int nextMask = mask | (1 << position);
                    List<PartialOrder> frontier = frontiers[nextMask] ??= [];
                    visited++;
                    if (frontier.Any(other => other.First <= next.First && other.Second <= next.Second))
                        continue;
                    frontier.RemoveAll(other => next.First <= other.First && next.Second <= other.Second);
                    frontier.Add(next);
                }
        }
        int[] Decode(ulong code)
        {
            int[] order = new int[sequence.Length];
            for (int index = 0; index < order.Length; index++)
            {
                order[index] = (int)(code & 63);
                code >>= 6;
            }
            return order;
        }
        int[] best = sequence;
        var bestBound = Recurrence.Bound(repeatedArity, length, ramp, best);
        foreach (PartialOrder state in frontiers[^1]!)
        {
            int[] candidate = Decode(state.Code);
            if (candidate.SequenceEqual(best))
                continue;
            var bound = Recurrence.Bound(repeatedArity, length, ramp, candidate);
            if (bound.PrefixFirst == bestBound.PrefixFirst && bound.PrefixSecond == bestBound.PrefixSecond)
                continue;
            if (bound.Upper * bestBound.Denominator < bestBound.Lower * bound.Denominator ||
                bound.Lower * bestBound.Denominator <= bestBound.Upper * bound.Denominator && Program.Side(repeatedArity, length, ramp, candidate) < Program.Side(repeatedArity, length, ramp, best))
            {
                best = candidate;
                bestBound = bound;
            }
        }
        return (best, visited);
    }

    internal static void Test()
    {
        List<object> results = [];
        foreach (int[] sequence in new[] { new[] { 9, 3, 5 }, new[] { 5, 14, 5, 2, 5 }, new[] { 2, 3, 4, 5, 6, 7, 8, 9 } })
        {
            var optimized = Optimize(4, 32, 7, sequence);
            var minimum = Program.Side(4, 32, 7, sequence);
            int permutations = 0;
            int[] working = (int[])sequence.Clone();
            void Enumerate(int start)
            {
                if (start == working.Length)
                {
                    minimum = System.Numerics.BigInteger.Min(minimum, Program.Side(4, 32, 7, working));
                    permutations++;
                    return;
                }
                HashSet<int> seen = [];
                for (int position = start; position < working.Length; position++)
                {
                    if (!seen.Add(working[position]))
                        continue;
                    (working[start], working[position]) = (working[position], working[start]);
                    Enumerate(start + 1);
                    (working[start], working[position]) = (working[position], working[start]);
                }
            }
            List<double> dynamicTimes = [], exhaustiveTimes = [];
            for (int trial = 0; trial < 12; trial++)
            {
                Stopwatch timer = Stopwatch.StartNew();
                optimized = Optimize(4, 32, 7, sequence);
                double dynamicMs = timer.Elapsed.TotalMilliseconds;
                permutations = 0;
                timer.Restart();
                Enumerate(0);
                double exhaustiveMs = timer.Elapsed.TotalMilliseconds;
                if (minimum != Program.Side(4, 32, 7, optimized.Sequence))
                    throw new InvalidOperationException("Order DP disagrees with exhaustive reference");
                if (trial >= 3)
                {
                    dynamicTimes.Add(dynamicMs);
                    exhaustiveTimes.Add(exhaustiveMs);
                }
            }
            results.Add(new
            {
                inputSequence = sequence,
                optimizedSequence = optimized.Sequence,
                optimized.States,
                permutations,
                warmups = 3,
                trials = 9,
                dynamicMedianMs = Benchmarks.Percentile(dynamicTimes.ToArray(), .5),
                dynamicP95Ms = Benchmarks.Percentile(dynamicTimes.ToArray(), .95),
                exhaustiveMedianMs = Benchmarks.Percentile(exhaustiveTimes.ToArray(), .5),
                exhaustiveP95Ms = Benchmarks.Percentile(exhaustiveTimes.ToArray(), .95),
                exact = true
            });
        }
        Program.Save("results/order-dp-tests.json", results);
        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(results, Program.Json));
    }
}
