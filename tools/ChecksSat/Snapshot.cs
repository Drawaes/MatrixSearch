using System.Diagnostics;
using System.Text.Json;

internal static class Snapshot
{
    internal static void Diversity(LiveSatClient client, string file)
    {
        using var stream = File.OpenRead(file);
        using var doc = JsonDocument.Parse(stream);
        foreach (var pool in doc.RootElement.GetProperty("Live").GetProperty("Defect").GetProperty("Pools").EnumerateArray())
        {
            int p = pool.GetProperty("P").GetInt32();
            if (p is not (3 or 5) || pool.GetProperty("Rank").GetInt32() != 47) continue;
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
            if (p is not (3 or 5) || pool.GetProperty("Rank").GetInt32() != 47) continue;
            int index = -1, traps = 0, others = 0;
            foreach (var item in pool.GetProperty("Archive").EnumerateArray())
            {
                index++;
                int errors = item.GetProperty("Errors").GetInt32();
                if (errors == 1 ? traps++ >= count : others++ >= 1) continue;
                int[] x = Array.ConvertAll(item.GetProperty("Factors").GetBytesFromBase64(), v => (int)v);
                if (Audit.Check("live", x, p) != errors) throw new InvalidDataException("Snapshot score");
                int seed = 8401 + 103 * index;
                var timer = Stopwatch.StartNew();
                var y = client.Repair(x, p, seed, budget);
                long ms = timer.ElapsedMilliseconds;
                int score = Audit.Check("live", y, p);
                if (score > errors || y.Length != x.Length || y.Any(v => (uint)v >= p)
                    || y.Chunk(16).Any(leg => leg.All(v => v == 0))) throw new InvalidDataException("Witness");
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
                for (int k = 0; k < 4; k++) sum += x[a + 4 * i + k] * x[b + 4 * k + j];
                if (sum % p != 0) return false;
            }
            return true;
        }

        int[] counts = new int[x.Length / 16];
        for (int i = 0; i < counts.Length; i++)
        for (int j = (i + 1) % 3; j < counts.Length; j += 3)
            if (Zero(i * 16, j * 16)) counts[i]++;
        Array.Sort(counts);
        return counts;
    }
}
