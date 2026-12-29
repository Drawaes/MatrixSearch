using System.Diagnostics;
using System.Text.Json;

// Run from the repository root. Live snapshots are optional.
string? live = "results/live-20261219";
bool stress = false;
for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--stress":
            stress = true;
            break;
        case "--no-live":
            live = null;
            break;
        case "--live" when i + 1 < args.Length:
            live = args[++i];
            break;
        default:
            throw new ArgumentException("ChecksEquivalence [--stress] [--no-live | --live <directory>]");
    }
}

static void Require(bool value, string name)
{
    if (!value)
        throw new InvalidDataException(name);
}

// Operate directly on row-major factors, independently of the packed verifier.
static int[] Transform(int[] f, int symmetry, Random rng)
{
    int[] result = new int[f.Length];
    int[] order = Enumerable.Range(0, f.Length / 48).ToArray();
    rng.Shuffle(order);
    for (int t = 0; t < order.Length; t++)
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < 16; i++)
            {
                int leg = symmetry < 3 ? (a + symmetry) % 3 : (symmetry - a) % 3;
                int j = symmetry < 3 ? i : i % 4 * 4 + i / 4;
                result[48 * t + 16 * a + i] = f[48 * order[t] + 16 * leg + j];
            }
    for (int k = 0; k < 96; k++)
    {
        int a = rng.Next(3), i = rng.Next(4), j = (i + rng.Next(1, 4)) % 4;
        for (int t = 0; t < f.Length; t += 48)
            for (int h = 0; h < 4; h++)
            {
                int u = t + 16 * a + h, v = t + 16 * ((a + 2) % 3) + 4 * h;
                result[u + 4 * i] ^= result[u + 4 * j];
                result[v + j] ^= result[v + i];
            }
    }
    return result;
}

static int[] Schoolbook()
{
    int[] f = new int[64 * 48];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
            {
                int o = (16 * i + 4 * j + k) * 48;
                f[o + 4 * i + j] = f[o + 16 + 4 * j + k] = f[o + 32 + 4 * k + i] = 1;
            }
    return f;
}

static void Positive(int[] f, Random rng, string label)
{
    var a = new LiveEquivalence(f);
    for (int i = 0; i < 6; i++)
    {
        int[] g = Transform(f, i, rng);
        var b = new LiveEquivalence(g);
        Array.Clear(g);
        Require(a.Signature == b.Signature, $"{label} signature {i}");
        Require(a.Equivalent(b), $"{label} forward {i}");
        Require(b.Equivalent(a), $"{label} reverse {i}");
    }
}

using var catalog = JsonDocument.Parse(File.ReadAllBytes("fixtures/binary47.json"));
var seeds = catalog.RootElement.GetProperty("seeds").Deserialize<int[][]>()!
    .Append(RankBinary.Read("upstream/schemes/schemes/known/alpha_tensor/factorizations_f2.npz", 4, 47)).ToArray();
Require(seeds.Length == 48 && seeds.All(x => RankBinary.Exact(x, 4)), "Binary seeds");
var watch = Stopwatch.StartNew();
var known = seeds.Select(x => new LiveEquivalence(x)).ToArray();
Console.WriteLine($"Cold 48 descriptors {watch.Elapsed.TotalMilliseconds:F3} ms");
// Exhaustive GL comparison from the scratch control, with the reference last.
int[] classes =
[
    0,1,1,3,0,3,1,3,1,1,3,3,3,3,1,3,
    1,3,1,3,3,1,1,3,24,3,3,1,3,3,0,1,
    32,3,32,3,32,32,0,3,3,3,3,24,3,24,3,24
];
int[] reps = classes.Distinct().ToArray();
for (int i = 0; i < known.Length; i++)
    for (int j = 0; j < known.Length; j++)
        Require(known[i].Equivalent(known[j]) == (classes[i] == classes[j]), $"Pair {i} {j}");
Console.WriteLine($"2304 ordered pairs passed. Class sizes {string.Join(',', classes.GroupBy(x => x).Select(g => g.Count()))}. Signatures {known.Select(x => x.Signature).Distinct().Count()}");
var rng = new Random(9047);
foreach (var seed in seeds) Positive(seed, rng, "Seed");
string[] files = Directory.Exists(live)
    ? Directory.GetFiles(live, "field-2-*.json").Order(StringComparer.Ordinal).ToArray() : [];
Console.WriteLine($"Checking {files.Length} live files ({live ?? "disabled"}).");
var liveRandom = new Random(1547);
foreach (var path in files)
{
    using var report = JsonDocument.Parse(File.ReadAllBytes(path));
    var f = report.RootElement.GetProperty("x").Deserialize<int[]>()!;
    Require(RankBinary.Exact(f, 4), path);
    var x = new LiveEquivalence(f);
    int[] hits = reps.Where(i => x.Equivalent(known[i])).ToArray();
    Require(hits.Length <= 1, path);
    Console.WriteLine($"{Path.GetFileName(path)} -> {(hits.Length == 0 ? "no certified seed match" : hits[0].ToString())}");
    Positive(f, liveRandom, path);
}

int[] school = Schoolbook();
for (int n = 2; n <= 64; n++)
{
    int[] f = Enumerable.Range(0, 48 * n).Select(_ => rng.Next(2)).ToArray();
    Positive(f, rng, $"Random {n}");
    Positive(school[..(48 * n)], rng, $"Truncated {n}");
    Array.Fill(f, 0);
    for (int i = 0; i < f.Length; i += 16)
        f[i] = f[i + 5] = f[i + 10] = f[i + 15] = 1;
    Positive(f, rng, $"Repeated identity {n}");
    int[] g = (int[])f.Clone();
    g[1] = 1;
    Require(!new LiveEquivalence(f).Equivalent(new(g)), $"Repeated negative {n}");
}
Console.WriteLine("Random, truncated schoolbook and repeated terms passed for ranks 2..64.");

static int[] Invertible(int n, Random rng)
{
    var f = new int[n * 48];
    for (int i = 0; i < f.Length; i += 16)
    {
        f[i] = f[i + 5] = f[i + 10] = f[i + 15] = 1;
        for (int k = 0; k < 32; k++)
        {
            int a = rng.Next(4), b = (a + rng.Next(1, 4)) % 4;
            for (int j = 0; j < 4; j++)
                f[i + a * 4 + j] ^= f[i + b * 4 + j];
        }
    }
    return f;
}
foreach (int n in new[] { 2, 3, 4, 8, 16, 32, 47, 64 })
{
    Positive(Invertible(n, rng), rng, $"Invertible {n}");
    Positive(Enumerable.Repeat(Invertible(1, rng), n).SelectMany(t => t).ToArray(), rng, $"One distinct {n}");
}
Console.WriteLine("Invertible and repeated full-rank factors passed.");

// ABC is the identity for both triples, so their point colors agree.
// Distinct multiplicities cannot be changed by an invertible action.
int[] unit = new int[48];
for (int i = 0; i < 48; i += 16) unit[i] = unit[i + 5] = unit[i + 10] = unit[i + 15] = 1;
int[] shear = (int[])unit.Clone();
shear[1] = shear[17] = 1;
var twoTwo = new LiveEquivalence([.. unit, .. unit, .. shear, .. shear]);
var threeOne = new LiveEquivalence([.. unit, .. unit, .. unit, .. shear]);
Require(twoTwo.Signature == threeOne.Signature && !twoTwo.Equivalent(threeOne) && !threeOne.Equivalent(twoTwo),
    "Equal signatures, unequal multiplicities");
Positive([.. unit, .. unit, .. shear, .. shear], rng, "Repeated shear");
// Both pairs contain (I,I,I) and (A,A^-1,I). The relative matrices
// have orders 5 and 15 respectively, preserved by conjugation and inversion.
static int[] Companion(int lastColumn)
{
    int[] term = new int[48];
    for (int j = 0; j < 4; j++)
    {
        term[32 + 5 * j] = 1;
        term[4 * j + 3] = lastColumn >> j & 1;
        if (j == 0)
            continue;
        term[4 * j + j - 1] = 1;
        term[16 + 4 * (j - 1) + j] = 1;
        term[16 + 4 * (j - 1)] = lastColumn >> j & 1;
    }
    term[16 + 12] = 1;
    return term;
}
var order5 = new LiveEquivalence([.. unit, .. Companion(15)]);
var order15 = new LiveEquivalence([.. unit, .. Companion(3)]);
Require(order5.Signature == order15.Signature && !order5.Equivalent(order15) && !order15.Equivalent(order5),
    "Equal signatures, unequal relative orders");
Positive([.. unit, .. Companion(15)], rng, "Order 5");
Positive([.. unit, .. Companion(3)], rng, "Order 15");
Console.WriteLine("Same-signature multiplicity controls passed.");
if (stress)
{
    for (int i = 0; i < 120; i++)
    {
        int[] t = Invertible(1 + i % 4, rng);
        Positive([.. t, .. t], rng, $"Dense trial {i}");
    }
    Console.WriteLine("120 dense stress trials passed.");
}

static void Measure(string label, int count, Func<int, bool> run)
{
    for (int i = 0; i < 200; i++)
        Require(run(i), label);
    long start = Stopwatch.GetTimestamp(), allocated = GC.GetAllocatedBytesForCurrentThread();
    for (int i = 0; i < count; i++)
        Require(run(i), label);
    double us = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
    long bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
    Console.WriteLine($"{label} {us / count:F3} us {bytes / count} B per call");
}
Measure("Descriptor", 10000, i => new LiveEquivalence(seeds[i % 48]).Signature == known[i % 48].Signature);
Measure("Matched", 10000, i => known[i % 48].Equivalent(known[classes[i % 48]]));
Measure("Different", 100000, i => !known[reps[i % 5]].Equivalent(known[reps[(i + 1) % 5]]));
