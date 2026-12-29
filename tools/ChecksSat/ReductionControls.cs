using System.Diagnostics;
using System.Text.Json;

internal static class ReductionControls
{
    internal static void Run(string path)
    {
        Exhaustive();
        using var input = File.OpenRead(path);
        using var doc = JsonDocument.Parse(input);
        var nodes = doc.RootElement.GetProperty("Live").GetProperty("Walk").GetProperty("Graph").GetProperty("Nodes");
        int[] target = new int[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    target[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;
        int index = 0;
        var watch = new Stopwatch();
        foreach (var node in nodes.EnumerateArray())
        {
            int[] x = Array.ConvertAll(node.GetProperty("Factors").GetBytesFromBase64(), b => (int)b);
            if (x.Length != 2256)
                continue;
            int[] cert = BinaryLift.Analyze(x, target).Certificate;
            if (cert.Length == 0)
                continue;
            int[] rigid = new int[8];
            for (int rep = 0; rep < 100; rep++)
            {
                var rng = new Random(8761 + 17 * index + 263 * rep);
                var (terms, mask) = BinaryRepair.Select(x, cert, [], rng, 12);
                for (int k = 0; k < rigid.Length; k++)
                {
                    watch.Start();
                    bool movable = BinaryReduction.CanChange(x, terms, mask, out _);
                    watch.Stop();
                    if (!movable)
                        rigid[k]++;
                    foreach (int t in terms)
                    {
                        int u = cert[rng.Next(cert.Length)];
                        mask[t + (u >> 8)] = mask[t + 16 + (u >> 4 & 15)] = mask[t + 32 + (u & 15)] = true;
                    }
                }
            }
            Console.WriteLine($"F2 parent={index++} rigid masks per 100 by expansion={string.Join(',', rigid)}");
        }
        Console.WriteLine($"Reduction time for {index * 800} masks={watch.ElapsedMilliseconds} ms");
    }

    private static void Exhaustive()
    {
        // Every nonzero two-coordinate leg is 01, 10 or 11. Enumerate all
        // ordered triples of products, then all equal-tensor alternatives.
        List<(int Bits, int Tensor)> states = [];
        for (int code = 0; code < 19683; code++)
        {
            int digits = code, bits = 0, tensor = 0;
            for (int i = 0; i < 9; i++, digits /= 3)
                bits |= (1 + digits % 3) << (2 * i);
            for (int t = 0; t < 18; t += 6)
                for (int u = 0; u < 8; u++)
                    tensor ^= ((bits >> (t + (u >> 2))) & (bits >> (t + 2 + (u >> 1 & 1))) &
                        (bits >> (t + 4 + (u & 1))) & 1) << u;
            states.Add((bits, tensor));
        }
        int[] offsets = [96, 0, 48];
        int[] positions = Enumerable.Range(0, 18).Select(i => i / 2 * 16 + i % 2).ToArray();
        int checkedCount = 0, rejected = 0;
        foreach (var group in states.GroupBy(s => s.Tensor))
            foreach (var parent in group)
            {
                int allowed = parent.Bits | (unchecked(parent.Bits * 48271) & 0x15555);
                var x = new int[144];
                var mask = new bool[144];
                for (int i = 0; i < positions.Length; i++)
                {
                    x[positions[i]] = parent.Bits >> i & 1;
                    mask[positions[i]] = (allowed >> i & 1) != 0;
                }
                bool movable = BinaryReduction.CanChange(x, offsets, mask, out var fixedLow);
                if (!movable)
                    rejected++;
                int forced = 0;
                for (int i = 0; i < positions.Length; i++)
                    if (fixedLow[positions[i]])
                        forced |= 1 << i;
                foreach (var other in group)
                {
                    if (other.Bits == parent.Bits || (other.Bits & ~allowed) != 0)
                        continue;
                    if (!movable || ((other.Bits ^ parent.Bits) & forced) != 0)
                        throw new InvalidDataException("Reduction removed a valid binary assignment");
                    checkedCount++;
                }
            }
        if (checkedCount == 0 || rejected == 0)
            throw new InvalidDataException("Vacuous presolve test");
        Console.WriteLine($"Preserved {checkedCount} valid alternatives, rejected {rejected}/{states.Count} masks");
    }
}
