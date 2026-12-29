using System.IO.Compression;
using System.Text.Json;

internal record Trial(string Family, int Seed, double[] Start, long[] Goal)
{
    public int Rank => Start.Length / 48;
    public double[] Target => Array.ConvertAll(Goal, c => c / 64.0);
}

internal static class Inputs
{
    // Output index is column * 4 + row, as in tr(ABC).
    internal static long[] Product(bool mixed = false)
    {
        long[] result = new long[4096];
        for (int row = 0; row < 4; row++)
            for (int mid = 0; mid < 4; mid++)
                for (int col = 0; col < 4; col++)
                {
                    int a = mixed && col % 2 == 1 ? mid * 4 + row : row * 4 + mid;
                    result[256 * a + 16 * (mid * 4 + col) + 4 * col + row] = 64;
                }
        return result;
    }

    // Independent integer coefficient expansion. Reversing the loop order
    // avoids dependence on the floating tensor contractions.
    internal static Int128[] Expand(long[] factors)
    {
        if (factors.Length % 48 != 0)
            throw new InvalidDataException();
        Int128[] t = new Int128[4096];
        checked
        {
            for (int q = 0; q < t.Length; q++)
                for (int k = 0; k < factors.Length; k += 48)
                    t[q] += (Int128)factors[k + (q >> 8)] * factors[k + 16 + ((q >> 4) & 15)]
                        * factors[k + 32 + (q & 15)];
        }
        return t;
    }

    internal static long[] Quantize(double[] x, long d) =>
        Array.ConvertAll(x, a => checked((long)Math.Round(a * d)));

    internal static bool Verify(long[] x, int denominator, long[] goal)
    {
        var t = Expand(x);
        for (int q = 0; q < t.Length; q++)
            if (checked(t[q] * 64) != (Int128)goal[q] * denominator * denominator * denominator)
                return false;
        return true;
    }

    internal static double[] Nearby(double[] x, int bits)
    {
        long d = 1L << bits;
        long[] f = Quantize(x, d);
        if (!x.SequenceEqual(f.Select(v => (double)v / d)))
            throw new InvalidDataException("Off grid");
        var exact = Expand(f);
        return Array.ConvertAll(exact, a => Math.ScaleB((double)a, -3 * bits));
    }

    internal static double[] Control()
    {
        using var json = JsonDocument.Parse(File.ReadAllBytes("results/orbit-rank48/best.json"));
        var x = json.RootElement.GetProperty("Terms").EnumerateArray().SelectMany(t =>
            new[] { "U", "V", "W" }.SelectMany(n => t.GetProperty(n).EnumerateArray().Select(e =>
            {
                var a = e.GetString()!.Split('/');
                return double.Parse(a[0]) / (a.Length == 1 ? 1 : double.Parse(a[1]));
            }))).ToArray();
        var q = Quantize(x, 4);
        if (x.Length != 48 * 48 || !Verify(q, 4, Product()))
            throw new InvalidDataException("Control");
        q[0]++;
        if (Verify(q, 4, Product()))
            throw new InvalidDataException("Mutation accepted");
        return x;
    }

    internal static double[] Panel()
    {
        using var archive = ZipFile.OpenRead("proofs/Matrix-thin-panels.zip");
        using var stream = archive.GetEntry("companion46.json")!.Open();
        using var json = JsonDocument.Parse(stream);
        var x = json.RootElement.GetProperty("terms").EnumerateArray().SelectMany(t =>
        {
            var b = t.GetProperty("b").Deserialize<int[]>()!;
            return t.GetProperty("a").EnumerateArray().Select(e => e.GetDouble() / 2)
                .Concat(Enumerable.Range(0, 16).Select(i => (double)b[(i % 4) * 4 + i / 4]))
                .Concat(t.GetProperty("c").EnumerateArray().Select(e => e.GetDouble()));
        }).ToArray();
        var mixed = Product(true);
        if (x.Length != 46 * 48 || !Verify(Quantize(x, 4), 4, mixed))
            throw new InvalidDataException("Mixed columns");
        var diff = Product().Zip(mixed, (a, b) => (a - b) / 64).ToArray();
        // Each nonzero output row has disjoint support, certifying independence over Q.
        for (int i = 0; i < 256; i++)
            if (diff.AsSpan(i * 16, 16).ToArray().Count(v => v != 0) > 1)
                throw new InvalidDataException("Overlapping rows");
        int rank = Enumerable.Range(0, 4096).Where(i => diff[i] != 0).Select(i => i % 16).Distinct().Count();
        Console.WriteLine($"Mixed panel verified. Nonzero differences {diff.Count(v => v != 0)}, output rank {rank}, relative error {Math.Sqrt(diff.Sum(d => d * d)) / 8:R}");
        return x;
    }

    private static double[] StrassenSquare()
    {
        // Rows are A, B and ordinary output coefficients in row-major order.
        int[][] m =
        [
            [1,0,0,1, 1,0,0,1, 1,0,0,1],
            [0,0,1,1, 1,0,0,0, 0,0,1,-1],
            [1,0,0,0, 0,1,0,-1, 0,1,0,1],
            [0,0,0,1, -1,0,1,0, 1,0,1,0],
            [1,1,0,0, 0,0,0,1, -1,1,0,0],
            [-1,0,1,0, 1,1,0,0, 0,0,0,1],
            [0,1,0,-1, 0,0,1,1, 1,0,0,0]
        ];
        var x = new double[49 * 48];
        for (int t = 0; t < 49; t++)
            for (int leg = 0; leg < 3; leg++)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        int k = leg == 2 ? j * 4 + i : i * 4 + j;
                        x[t * 48 + leg * 16 + k] = m[t / 7][leg * 4 + i / 2 * 2 + j / 2] * m[t % 7][leg * 4 + i % 2 * 2 + j % 2];
                    }
        if (!Verify(Quantize(x, 1), 1, Product()))
            throw new InvalidDataException("Strassen");
        return x;
    }

    internal static IEnumerable<Trial> Cases()
    {
        var panel = Panel();
        yield return new("panel", 0, panel, Product());
        // Supply one unit term covering a missing normal coefficient.
        double[] extra = new double[48];
        extra[1] = extra[16 + 5] = extra[32 + 4] = 1;
        yield return new("panel", 0, [.. panel, .. extra], Product());

        // Perturb both halves so a block diagonal target cannot confine the path
        // to two independent 23-term problems. Each perturbed tensor is exact.
        var square = StrassenSquare();
        for (int r = 46; r <= 47; r++)
            for (int seed = 1; seed <= 3; seed++)
            {
                Random rng = new(3700 + seed);
                double[] perturbed = r == 46 ? [.. panel] : [.. panel, .. extra];
                for (int k = 0; k < perturbed.Length; k += 16)
                    perturbed[k + rng.Next(16)] += rng.Next(2) == 0 ? -.03125 : .03125;
                yield return new("mixed", seed, perturbed, Product());
                int[] order49 = Enumerable.Range(0, 49).OrderBy(_ => rng.Next()).ToArray();
                var chosen = order49.Take(r).ToHashSet();
                yield return new("strassen", seed, square.Where((_, i) => chosen.Contains(i / 48)).ToArray(), Product());
            }

        var x = Control();
        for (int r = 46; r <= 48; r++)
        {
            var plant = x[..(r * 48)];
            long[] goal = Array.ConvertAll(Expand(Quantize(plant, 4)), v => checked((long)v));
            if (r == 48 && !goal.SequenceEqual(Product()))
                throw new InvalidDataException();
            for (int seed = 1; seed <= 3; seed++)
            {
                Random rng = new(1200 + seed);
                double[] noisy = [.. plant];
                for (int i = 0; i < 12; i++)
                {
                    int j;
                    do
                        j = rng.Next(noisy.Length);
                    while (noisy[j] != 0);
                    noisy[j] = rng.Next(2) == 0 ? -.25 : .25;
                }
                yield return new("plant", seed, noisy, goal);
            }
        }

        // Select small individual products, with several deletion patterns.
        int[] order = Enumerable.Range(0, 48).OrderBy(k => Tensor.Weight(x, k * 48)).ToArray();
        for (int r = 46; r <= 47; r++)
            for (int seed = 0; seed < 4; seed++)
            {
                var remove = order.Skip(seed * 2).Take(48 - r).ToHashSet();
                yield return new("deleted", seed, x.Where((_, i) => !remove.Contains(i / 48)).ToArray(), Product());
            }

        foreach (var c in Checkpoint(false))
            yield return c;
    }

    internal static IEnumerable<Trial> Checkpoint(bool tiers)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("results/rank-5d-20261213-1410/search/checkpoint.json"));
        foreach (int r in new[] { 46, 47 })
        {
            var pool = doc.RootElement.GetProperty("Elites").EnumerateArray()
                .SelectMany(a => a.EnumerateArray()).Where(a => a.GetProperty("Rank").GetInt32() == r)
                .OrderBy(a => a.GetProperty("Loss").GetDouble())
                .Select(a => (data: a, x: a.GetProperty("Factors").Deserialize<double[]>()!)).ToArray();
            int[] bounds = tiers ? [64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 0] : [0];
            foreach (int limit in bounds)
            {
                var (elite, y) = pool.First(p => limit == 0 ||
                    Enumerable.Range(0, r).Sum(k => Tensor.Weight(p.x, 48 * k)) / 8 <= limit + 1e-6);
                var err = Tensor.Distance(Tensor.Map(y), new Trial("", 0, y, Product()).Target);
                if (y.Length != 48 * r || Math.Abs(err * err - elite.GetProperty("Loss").GetDouble()) > 1e-9)
                    throw new InvalidDataException("Checkpoint");
                int bits = tiers ? 32 : 20;
                int round = elite.GetProperty("Round").GetInt32();
                Console.WriteLine($"Source rank {r}, initial limit {limit}, round {round}, relative error {err / 8:R}");
                yield return new(tiers ? "tier" : "elite", tiers ? limit : round,
                    Array.ConvertAll(Quantize(y, 1L << bits), v => Math.ScaleB((double)v, -bits)), Product());
            }
        }
    }
}
