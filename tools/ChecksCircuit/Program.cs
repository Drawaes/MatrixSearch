using System.Text.Json;
using PairCircuit = RankGpu.PairCircuit;

internal static class CircuitChecks
{
    private sealed record Witness(ulong[] Class3, ulong[] Vertex172, ulong[] Class4, PairCircuit.Bridge? Proof, PairCircuit.Move[]? LocalPath, ulong[] Class1, ulong[] Class2, ulong[] Class5);

    // Independent of the production tensor builder. Compare every basis
    // product (i,j)(k,l) with its 16-bit output in trace coordinates.
    private static void CheckTerms(ulong[] terms)
    {
        PairCircuit.Check(terms);
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                int expected = i % 4 == j / 4 ? 1 << (j % 4 * 4 + i / 4) : 0;
                int actual = 0;
                foreach (ulong term in terms)
                    if (((term >> i) & (term >> (16 + j)) & 1) != 0)
                        actual ^= (ushort)(term >> 32);
                if (actual != expected)
                    throw new InvalidDataException($"Incorrect product at ({i}, {j}).");
            }
    }

    private static void Replay(ulong[] terms, IEnumerable<PairCircuit.Move> steps)
    {
        CheckTerms(terms);
        foreach (var step in steps)
        {
            terms = PairCircuit.Apply(terms, step);
            CheckTerms(terms);
        }
    }

    // Every allowed basis action preserves each matrix rank. Sorting the
    // three ranks and then all terms also removes the order of legs and terms.
    private static int[] Profile(ulong[] words)
    {
        static int Rank(ulong x)
        {
            Span<int> pivot = stackalloc int[4];
            pivot.Clear();
            int rank = 0;
            for (int i = 0; i < 4; i++)
            {
                int row = (int)(x >> (4 * i)) & 15;
                for (int j = 0; j < 4; j++)
                {
                    if ((row & (1 << j)) == 0)
                        continue;
                    if (pivot[j] == 0)
                    {
                        pivot[j] = row;
                        rank++;
                        break;
                    }
                    row ^= pivot[j];
                }
            }
            return rank;
        }
        return words.Select(t => (1 << (Rank(t) * 2)) + (1 << (Rank(t >> 16) * 2)) + (1 << (Rank(t >> 32) * 2))).Order().ToArray();
    }

    private static bool Same(ulong[] a, ulong[] b) =>
        new LiveEquivalence(RankBinary.Expand(a)).Equivalent(new(RankBinary.Expand(b)));

    private static PairCircuit.Bridge Search(Witness w)
    {
        foreach (var left in PairCircuit.Descents(w.Vertex172))
        {
            if (!Same(left.End, w.Class3))
                continue;
            foreach (var move in PairCircuit.Exchanges(w.Vertex172))
            {
                var state = PairCircuit.Apply(w.Vertex172, move);
                foreach (var right in PairCircuit.Descents(state))
                {
                    if (right.End.SequenceEqual(w.Class4))
                        return new(PairCircuit.Reverse(left), move, right);
                }
            }
        }
        throw new InvalidDataException("No circuit");
    }

    private static void Verify(Witness w)
    {
        var bridge = w.Proof ?? throw new InvalidDataException("Missing path");
        foreach (var words in new[] { w.Class3, w.Vertex172, w.Class4 })
            CheckTerms(words);
        if (w.Class3.Length != 47 || w.Vertex172.Length != 48 || w.Class4.Length != 47 ||
           Profile(w.Class3).SequenceEqual(Profile(w.Class4)) || !Same(w.Class3, bridge.Into.Start) ||
           !w.Vertex172.SequenceEqual(bridge.Into.End) || !w.Class4.SequenceEqual(bridge.Out.End))
            throw new InvalidDataException("Incorrect endpoints");
        PairCircuit.Verify(bridge);
        Replay(bridge.Into.Start, [.. bridge.Into.Steps, bridge.Exchange, .. bridge.Out.Steps]);
        var x = bridge.Into.Start;
        int peak = 47, index = 0;
        foreach (var move in w.LocalPath ?? throw new InvalidDataException("No local witness"))
        {
            if (move.Kind is not ("split" or "flip" or "merge"))
                throw new InvalidDataException("Expected only elementary moves");
            x = PairCircuit.Apply(x, move);
            CheckTerms(x);
            peak = Math.Max(peak, x.Length);
            if (++index == bridge.Into.Steps.Length && !x.SequenceEqual(w.Vertex172))
                throw new InvalidDataException("Wrong via");
            if (index < w.LocalPath.Length && x.Length <= 47)
                throw new InvalidDataException("Intermediate rank");
        }
        if (peak > 64 || !x.SequenceEqual(w.Class4))
            throw new InvalidDataException("Local path failed");
        foreach (var terms in new[] { w.Class3, w.Class4 })
            if (RankBinary.Liftable(RankBinary.Expand(terms), 4, out _, out _))
                throw new InvalidDataException("Unexpected lift");
    }

    private static void CheckReferenceFamily(Witness w)
    {
        ulong[][] roots = [w.Class1, w.Class2, w.Class3, w.Class4, w.Class5];
        int pairs = 0, max = 0;
        foreach (var x in roots)
        {
            CheckTerms(x);
            if (x.Length != 47 || roots.Count(y => Profile(x).SequenceEqual(Profile(y))) != 1)
                throw new InvalidDataException("Non-distinct reference class");
            foreach (var y in roots)
            {
                if (x == y)
                    continue;
                // The stored representatives share a product span. Demand
                // the literal target multiset, with no basis change here.
                var move = PairCircuit.Exchanges(x).First(m => PairCircuit.Apply(x, m).SequenceEqual(y));
                var steps = PairCircuit.Elementary(new(new(x, [], x), move, new(y, [], y)), 128);
                Replay(x, steps);
                if (steps.Length == 0)
                    throw new InvalidDataException("Expected elementary exchange");
                int rank = 47;
                foreach (var op in steps)
                {
                    rank += op.Kind switch { "split" => 1, "merge" => -1, "flip" => 0, _ => throw new InvalidDataException() };
                    max = Math.Max(max, rank);
                }
                pairs++;
            }
        }
        Console.WriteLine($"Replayed {pairs} ordered reference pairs, peak {max} products.");
    }

    private static void Main(string[] args)
    {
        string file = args.Length == 0 ? "proofs/binary-circuit-3-4.json" : args[0];
        var w = JsonSerializer.Deserialize<Witness>(File.ReadAllBytes(file))!;
        var path = Search(w);
        if (w.Proof == null && args is [_, "--generate"])
        {
            w = w with { Proof = path, LocalPath = PairCircuit.Elementary(path, 512) };
            Verify(w);
            File.WriteAllText(file, JsonSerializer.Serialize(w, new JsonSerializerOptions { WriteIndented = true }) + "\n");
        }
        Verify(w);
        Verify(w with { Proof = path });
        CheckReferenceFamily(w);
        var fresh = PairCircuit.Elementary(path, 16);
        if (fresh.Length == 0)
            throw new InvalidDataException("No live expansion");
        Verify(w with { Proof = path, LocalPath = fresh });
        int rejected = 0;
        void Reject(Witness bad)
        {
            try
            { Verify(bad); }
            catch (InvalidDataException)
            {
                rejected++;
                return;
            }
            throw new Exception("Accepted corruption");
        }
        Reject(w with { Class4 = w.Class3 });
        Reject(w with { LocalPath = w.LocalPath![..^1] });
        Reject(w with { Proof = path with { Exchange = path.Exchange with { Mask = 0 } } });
        Reject(w with { Proof = path with { Exchange = path.Exchange with { Mask = 1UL << path.Exchange.I } } });
        Reject(w with { Proof = path with { Into = path.Into with { Steps = [path.Exchange] } } });
        Reject(w with { Proof = path with { Out = path.Out with { Steps = [] } } });
        Reject(w with { Proof = path with { Into = path.Into with { Steps = [] } } });
        ulong[] corrupt = [.. w.Vertex172];
        corrupt[0] ^= 1;
        Reject(w with { Vertex172 = corrupt });
        Console.WriteLine($"Class 3 -> 172 -> class 4 verified and rediscovered. {rejected} corruptions rejected.");
        Console.WriteLine($"Support {System.Numerics.BitOperations.PopCount(path.Exchange.Mask)}, both endpoints obstructed modulo four.");
    }
}
