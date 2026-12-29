using System.Diagnostics;
using System.Text.Json;
using LiveSpan = RankGpu.LiveSpan;

internal static partial class SpanChecks
{
    private static int Leg(ulong term, int a) => (int)((term >> (16 * a)) & 65535);
    private static void Require(bool ok, string message)
    {
        if (!ok)
            throw new InvalidDataException(message);
    }

    private static ulong[] Pack(int[] f)
    {
        var result = new ulong[f.Length / 48];
        for (int i = 0; i < f.Length; i++)
            result[i / 48] |= (ulong)f[i] << (i % 48);
        Array.Sort(result);
        return result;
    }

    // Apply trace rotations/reflections on individual entries and change
    // bases at all three vertices by random elementary row operations.
    private static ulong[] Transform(ulong[] terms, int mode, Random rng)
    {
        int[] f = new int[terms.Length * 48];
        for (int t = 0; t < terms.Length; t++)
            for (int leg = 0; leg < 3; leg++)
                for (int i = 0; i < 16; i++)
                {
                    int a = mode < 3 ? (mode + leg) % 3 : (mode - leg) % 3;
                    int bit = mode < 3 ? i : i / 4 + (i % 4) * 4;
                    f[48 * t + 16 * leg + i] = (Leg(terms[t], a) >> bit) & 1;
                }
        for (int step = 0; step < 96; step++)
        {
            int leg = step % 3, i = rng.Next(4), j = (i + rng.Next(1, 4)) % 4;
            for (int t = 0; t < f.Length; t += 48)
                for (int k = 0; k < 4; k++)
                {
                    int row = t + 16 * leg + k;
                    int column = t + 16 * ((leg + 2) % 3) + 4 * k;
                    f[row + 4 * i] ^= f[row + 4 * j];
                    f[column + j] ^= f[column + i];
                }
        }
        var transformed = Pack(f);
        rng.Shuffle(transformed);
        return transformed;
    }

    private static ulong[] Split(ulong[] terms, Random rng)
    {
        int t = rng.Next(terms.Length), leg = rng.Next(3);
        int part;
        do
            part = rng.Next(1, 65536);
        while (part == Leg(terms[t], leg));
        ulong bits = (ulong)part << (16 * leg);
        ulong[] next = [.. terms, (terms[t] & ~(65535UL << (16 * leg))) | bits];
        next[t] ^= bits;
        Array.Sort(next);
        return next;
    }

    private static string Check(ulong[] terms)
    {
        ulong[] copy = [.. terms];
        string key = LiveSpan.Profile(terms);
        Require(copy.SequenceEqual(terms), "Profile modified its input");
        var expected = Reference(terms);
        Require(expected.Key == key, $"Reference mismatch at {terms.Length} terms");
        return expected.Dimensions;
    }

    private static void Generators(ulong[] seed)
    {
        // Add two copies of a generator already in all three spaces.
        ulong[] redundant = [.. seed, seed[0], seed[0]];
        Exact(redundant);
        Require(LiveSpan.Profile(seed) == LiveSpan.Profile(redundant), "Redundant generators");
        // Append a zero sum A,B,C,A+B+C to a common-leg slice. Changing
        // A,B,C to A+C,B+C,C preserves the sum and both affected spaces
        // while changing the ranks of the individual generators.
        for (int leg = 0; leg < 3; leg++)
        {
            ulong common = 0x000100010001UL & ~(65535UL << (16 * leg));
            ulong Term(int m) => common | ((ulong)m << (16 * leg));
            ulong[] first = [.. seed, Term(1), Term(2), Term(32), Term(35)];
            ulong[] second = [.. seed, Term(33), Term(34), Term(32), Term(35)];
            Exact(first);
            Exact(second);
            Require(LiveSpan.Profile(first) == LiveSpan.Profile(second), "Changed generating basis");
            Check(second);
        }
    }

    private static void Symmetries(ulong[] terms, Random rng)
    {
        string key = LiveSpan.Profile(terms);
        ulong[] shuffled = [.. terms];
        rng.Shuffle(shuffled);
        Require(LiveSpan.Profile(shuffled) == key, "Product permutation");
        for (int mode = 0; mode < 6; mode++)
        {
            var image = Transform(terms, mode, rng);
            Exact(image);
            Require(key == LiveSpan.Profile(image), $"Trace or GL mismatch {terms.Length}/{mode}");
        }
        // The key also forgets which index within each matrix is the row.
        // This stronger symmetry of the profile need not preserve the tensor.
        for (int axis = 0; axis < 3; axis++)
        {
            ulong[] transposed = [.. terms];
            for (int t = 0; t < terms.Length; t++)
            {
                int matrix = Leg(terms[t], axis), dual = 0;
                for (int i = 0; i < 16; i++)
                    dual |= ((matrix >> i) & 1) << (i % 4 * 4 + i / 4);
                transposed[t] ^= (ulong)(matrix ^ dual) << (16 * axis);
            }
            Require(LiveSpan.Profile(transposed) == key, "Factor transpose");
        }
    }

    private static bool Invertible(int matrix)
    {
        for (int mask = 1; mask < 16; mask++)
        {
            int sum = 0;
            for (int i = 0; i < 4; i++)
                if ((mask & (1 << i)) != 0)
                    sum ^= (matrix >> (4 * i)) & 15;
            if (sum == 0)
                return false;
        }
        return true;
    }

    // Split just the first factor of the same product into two invertibles.
    // Every example has the same individual matrix ranks and pair dimensions.
    private static void SameRanks(ulong[] seed)
    {
        int a = Leg(seed[0], 0);
        ulong other = seed[0] & ~65535UL;
        var keys = new HashSet<string>();
        var dimensions = new HashSet<string>();
        var rng = new Random(4754);
        for (int i = 0; i < 12; i++)
        {
            int x;
            do
                x = rng.Next(1, 65536);
            while (!Invertible(x) || !Invertible(a ^ x));
            ulong[] terms = [.. seed, other | (uint)x];
            terms[0] ^= (uint)x;
            Array.Sort(terms);
            Exact(terms);
            dimensions.Add(Check(terms));
            keys.Add(LiveSpan.Profile(terms));
        }
        Require(dimensions.Count == 1 && keys.Count > 1, "Equal-rank split control");
        Console.WriteLine($"Equal matrix ranks and dimensions {dimensions.Single()}, {keys.Count} profiles from 12 splits");
    }

    private static void Boundary()
    {
        // Schoolbook uses the top bit of each 64-bit support mask.
        ulong[] schoolbook = new ulong[64];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    schoolbook[16 * i + 4 * j + k] = (1UL << (4 * i + j)) |
                        (1UL << (16 + 4 * j + k)) | (1UL << (32 + 4 * k + i));
        Exact(schoolbook);
        Require(Check(schoolbook) == "64/64/64", "Schoolbook dimension");
        Require(Check(Enumerable.Repeat(0xffffffffffffUL, 47).ToArray()) == "1/1/1", "Repeated generator");
        foreach (ulong[] invalid in new ulong[][] { [], new ulong[65], [1UL << 48] })
        {
            try
            { LiveSpan.Profile(invalid); }
            catch (ArgumentException) { continue; }
            throw new InvalidDataException("Accepted invalid packing or length");
        }
    }

    private static void Benchmark(string label, List<ulong[]> samples)
    {
        for (int i = 0; i < 128; i++)
            LiveSpan.Profile(samples[i % samples.Count]);
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        long start = Stopwatch.GetTimestamp();
        const int iterations = 1024;
        for (int i = 0; i < iterations; i++)
            LiveSpan.Profile(samples[i % samples.Count]);
        double us = Stopwatch.GetElapsedTime(start).TotalMicroseconds / iterations;
        long bytes = (GC.GetAllocatedBytesForCurrentThread() - allocated) / iterations;
        Console.WriteLine($"{label}, {iterations} warm CPU profiles, {us:F2} us/profile, {bytes} allocated bytes/profile");
    }

    private static void Main()
    {
        using var proof = JsonDocument.Parse(File.ReadAllBytes("proofs/binary-circuit-3-4.json"));
        var classes = Enumerable.Range(1, 5).Select(i =>
            proof.RootElement.GetProperty($"Class{i}").Deserialize<ulong[]>()!).ToArray();
        using var catalog = JsonDocument.Parse(File.ReadAllBytes("fixtures/binary47.json"));
        var seeds = catalog.RootElement.GetProperty("seeds").Deserialize<int[][]>()!.Select(Pack).ToArray();
        foreach (var seed in seeds)
            Exact(seed);
        var catalogKeys = seeds.Select(LiveSpan.Profile).ToHashSet();
        Console.WriteLine($"Catalog profiles {catalogKeys.Count} from {seeds.Length} seeds");
        Boundary();
        SameRanks(classes[2]);
        Generators(classes[0]);
        var before = proof.RootElement.GetProperty("Vertex172").Deserialize<ulong[]>()!;
        var after = proof.RootElement.GetProperty("Proof").GetProperty("Out").GetProperty("Start").Deserialize<ulong[]>()!;
        Exact(before);
        Exact(after);
        Console.WriteLine($"Circuit exchange dimensions {Check(before)} to {Check(after)}");
        Require(LiveSpan.Profile(before) != LiveSpan.Profile(after), "Missed circuit exchange");
        var rng = new Random(47054);
        var transformations = new Random(1230);
        var samples = new List<ulong[]>();
        var dimensions = new HashSet<string>();
        var profiles = new HashSet<string>();
        int verified = 0;
        foreach (var seed in classes)
        {
            string dims = Check(seed);
            dimensions.Add(dims);
            string profile = LiveSpan.Profile(seed);
            profiles.Add(profile);
            Console.WriteLine($"Rank 47 pair dimensions {dims}, profile {profile}");
            for (int path = 0; path < 8; path++)
            {
                ulong[] x = seed;
                for (int rank = 47; rank <= 54; rank++)
                {
                    if (rank != 47)
                        x = Split(x, rng);
                    Exact(x);
                    if (path == 0 && rank > 47)
                        Check(x);
                    if (path == 0 || rank > 47)
                        samples.Add(x);
                    if (path == 0)
                    {
                        Symmetries(x, transformations);
                        verified++;
                    }
                }
            }
        }
        Require(profiles.Count == 5 && dimensions.Count == 1, "Endpoint discrimination");
        Require(catalogKeys.SetEquals(profiles), "Catalog and class representatives");
        Console.WriteLine($"{dimensions.Count} dimension triples, {profiles.Count} profiles for five endpoint classes");
        Console.WriteLine($"{verified * 6} GL and trace tests, {verified} permutations, {verified * 3} individual transposes");
        string[] keys = samples.Select(LiveSpan.Profile).ToArray();
        Console.WriteLine($"{keys.Distinct().Count()} profiles in {samples.Count} exact samples");
        // Packed elimination costs depend on sparsity and product order.
        var changed = samples.Select(x => Transform(x, 0, transformations)).ToList();
        foreach (var x in changed)
            Array.Sort(x);
        Require(keys.SequenceEqual(changed.Select(LiveSpan.Profile)), "Changed coordinates");
        Benchmark("Original coordinates", samples);
        Benchmark("Random GL coordinates", changed);
    }
}
