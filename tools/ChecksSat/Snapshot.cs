using System.Diagnostics;
using System.Text.Json;

internal static class Snapshot
{
    internal static void Binary(LiveSatClient client, string path, int budget)
    {
        using var input = File.OpenRead(path);
        using var doc = JsonDocument.Parse(input);
        var graph = doc.RootElement.GetProperty("Live").GetProperty("Walk").GetProperty("Graph");
        var parents = graph.GetProperty("Nodes").EnumerateArray()
            .Select(node => Array.ConvertAll(node.GetProperty("Factors").GetBytesFromBase64(), v => (int)v))
            .Where(x => x.Length == 2256).ToArray();
        var classes = parents.Select(x => new LiveEquivalence(x)).ToArray();
        var seen = new HashSet<string>();
        int[] target = new int[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    target[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;
        for (int i = 0; i < parents.Length; i++)
        {
            var x = parents[i];
            if (!RankBinary.Exact(x, 4))
                throw new InvalidDataException("Bad checkpoint");
            int failures = RankBinary.Obstructions(x, 4, out _, out _);
            var proof = BinaryLift.Analyze(x, target);
            if (proof.Failures != failures)
                throw new InvalidDataException("Obstruction count");
            if (failures != 0)
                CheckCertificate(x, target, proof.Certificate);
            var watch = Stopwatch.StartNew();
            var result = client.Repair(x, 2, 783 + i, budget);
            long elapsed = watch.ElapsedMilliseconds;
            bool changed = !x.SequenceEqual(result);
            if (changed && Audit.Check("live", result, 4) != 0)
                throw new InvalidDataException("Bad lift");
            var variants = client.TakeBinaryVariants();
            if (variants.Length > 4 || client.TakeBinaryVariants().Length != 0)
                throw new InvalidDataException("Drain");
            Console.WriteLine($"F2 parent={i} failures={failures} certificate={proof.Certificate.Length} changed={changed} variants={variants.Length} elapsed={elapsed}");
            foreach (int[] v in variants)
            {
                string key = string.Join(',', RankBinary.Pack(v).Order());
                if (!seen.Add(key) || RankBinary.Pack(v).Order().SequenceEqual(RankBinary.Pack(x).Order())
                    || v.Any(c => (uint)c > 1) || Audit.Check("live", v, 2) != 0 || !RankBinary.Exact(v, 4))
                    throw new InvalidDataException("Bad graph variant");
                int count = RankBinary.Obstructions(v, 4, out _, out _);
                if (count == 0)
                    throw new InvalidDataException("Liftable endpoint in graph-only response");
                var eq = new LiveEquivalence(v);
                int id = Array.FindIndex(classes, c => c.Equivalent(eq));
                Console.WriteLine($"  variant failures={count} class={id}");
            }
        }
    }

    internal static void CheckCertificate(int[] x, int[] target, int[] cells)
    {
        int[] columns = new int[x.Length];
        int rhs = 0;
        foreach (int u in cells)
        {
            int d = target[u];
            for (int t = 0; t < x.Length; t += 48)
            {
                int a = t + u / 256, b = t + 16 + u / 16 % 16, c = t + 32 + u % 16;
                columns[a] ^= x[b] * x[c];
                columns[b] ^= x[a] * x[c];
                columns[c] ^= x[a] * x[b];
                d -= x[a] * x[b] * x[c];
            }
            if (d % 2 != 0)
                throw new InvalidDataException("Bad certificate row");
            rhs += d / 2;
        }
        if ((rhs & 1) == 0 || columns.Any(v => v != 0))
            throw new InvalidDataException("Bad obstruction certificate");
    }

    internal static void Diversity(LiveSatClient client, string file)
    {
        using var stream = File.OpenRead(file);
        using var doc = JsonDocument.Parse(stream);
        foreach (var pool in doc.RootElement.GetProperty("Live").GetProperty("Defect").GetProperty("Pools").EnumerateArray())
        {
            int p = pool.GetProperty("P").GetInt32();
            if (p is not (3 or 5) || pool.GetProperty("Rank").GetInt32() != 47)
                continue;
            var entry = pool.GetProperty("Archive").EnumerateArray().First(e => e.GetProperty("Errors").GetInt32() == 1);
            int[] x = Array.ConvertAll(entry.GetProperty("Factors").GetBytesFromBase64(), v => (int)v);
            string Key(int[] v) => string.Join(',', v.Chunk(48).Select(term =>
                string.Concat(term.Select(c => c == 0 ? '0' : '1'))).Order(StringComparer.Ordinal));
            HashSet<string> masks = [];
            for (int seed = 0; seed < 12; seed++)
            {
                int[] y = client.Repair(x, p, seed, 200);
                if (Audit.Check("live", y, p) > 1 || y.Chunk(16).Any(leg => leg.All(v => v == 0)))
                    throw new InvalidDataException("Bad tie");
                masks.Add(Key(y));
            }
            masks.Remove(Key(x));
            Console.WriteLine($"F{p} distinct changed support multisets from one input: {masks.Count}/12");
        }
    }

    internal static void Run(LiveSatClient client, string file, int count, int budget)
    {
        using var stream = File.OpenRead(file);
        using var doc = JsonDocument.Parse(stream);
        var pools = doc.RootElement.GetProperty("Live").GetProperty("Defect").GetProperty("Pools");
        Console.WriteLine("p,index,seed,errors,result,changed,supportEdits,incidenceChanged,ms");
        foreach (var pool in pools.EnumerateArray())
        {
            int p = pool.GetProperty("P").GetInt32();
            if (p is not (3 or 5) || pool.GetProperty("Rank").GetInt32() != 47)
                continue;
            int index = -1, traps = 0, others = 0;
            foreach (var item in pool.GetProperty("Archive").EnumerateArray())
            {
                index++;
                int errors = item.GetProperty("Errors").GetInt32();
                if (errors == 1 ? traps++ >= count : others++ >= 1)
                    continue;
                int[] x = Array.ConvertAll(item.GetProperty("Factors").GetBytesFromBase64(), v => (int)v);
                if (Audit.Check("live", x, p) != errors)
                    throw new InvalidDataException("Snapshot score");
                int seed = 8401 + 103 * index;
                var timer = Stopwatch.StartNew();
                var y = client.Repair(x, p, seed, budget);
                long ms = timer.ElapsedMilliseconds;
                int score = Audit.Check("live", y, p);
                if (score > errors || y.Length != x.Length || y.Any(v => (uint)v >= p)
                    || y.Chunk(16).Any(leg => leg.All(v => v == 0)))
                    throw new InvalidDataException("Witness");
                bool changed = !x.SequenceEqual(y);
                int edits = x.Zip(y).Count(t => (t.First == 0) != (t.Second == 0));
                bool incidence = !Profile(x, p).SequenceEqual(Profile(y, p));
                Console.WriteLine($"{p},{index},{seed},{errors},{score},{changed},{edits},{incidence},{ms}");
            }
        }
    }

    // Zero products of adjacent factor matrices survive invertible changes of
    // basis, individual rescalings and term permutations. Equality is inconclusive.
    private static int[] Profile(int[] x, int p)
    {
        bool Zero(int a, int b)
        {
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    int sum = 0;
                    for (int k = 0; k < 4; k++)
                        sum += x[a + 4 * i + k] * x[b + 4 * k + j];
                    if (sum % p != 0)
                        return false;
                }
            return true;
        }

        int[] counts = new int[x.Length / 16];
        for (int i = 0; i < counts.Length; i++)
            for (int j = (i + 1) % 3; j < counts.Length; j += 3)
                if (Zero(i * 16, j * 16))
                    counts[i]++;
        Array.Sort(counts);
        return counts;
    }
}
