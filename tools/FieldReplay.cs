#:property PublishAot=false
#:property AllowUnsafeBlocks=true
using System.Runtime.InteropServices;
using System.Text.Json;

// Replays batches recorded with MATRIX_FIELD_CAPTURE through field_modes_batch and reports
// the CUDA event time of each call. Outputs are reduced to two sums so that two builds of
// the library can be compared for identical results.
//   dotnet run --file tools/FieldReplay.cs -- <capture directory> --library bin [--iterations 40] [--only field-003]
if (args.Length < 1 || args[0].StartsWith("--"))
    throw new ArgumentException("Usage: FieldReplay <capture directory> --library <directory or file> [--iterations N] [--only file]");
string directory = args[0];
string library = Option("--library") ?? throw new ArgumentException("Pass --library with matrix_field or its directory");
int iterations = Option("--iterations") is { } count ? int.Parse(count) : 40;
string? only = Option("--only"), dump = Option("--dump");
if (Directory.Exists(library))
    library = Path.Combine(library, OperatingSystem.IsWindows() ? "matrix_field.dll" : "libmatrix_field.so");
if (!File.Exists(library)) throw new FileNotFoundException("CUDA field library not found", library);
NativeLibrary.SetDllImportResolver(typeof(FieldReplay).Assembly, (name, _, _) => name == "matrix_field" ? NativeLibrary.Load(library) : 0);

var results = new List<object>();
string[] files = Directory.Exists(directory) ? Directory.EnumerateFiles(directory, "field-*.bin").Order(StringComparer.Ordinal).ToArray() : [];
Console.Error.WriteLine($"{Path.GetFullPath(directory)}: {files.Length} batches, {Path.GetFullPath(library)}");
foreach (string path in files)
{
    if (only != null && Path.GetFileName(path) != only)
        continue;
    using var reader = new BinaryReader(File.OpenRead(path));
    int systems = reader.ReadInt32(), offsets = reader.ReadInt32(), terms = reader.ReadInt32();
    int scores = reader.ReadInt32(), delta = reader.ReadInt32(), rhs = reader.ReadInt32();
    int[] primes = Ints(reader, systems), rows = Ints(reader, systems), cols = Ints(reader, systems), sides = Ints(reader, systems);
    int[] trials = Ints(reader, systems), passes = Ints(reader, systems), seeds = Ints(reader, systems);
    int[] allOffsets = Ints(reader, offsets), allTerms = Ints(reader, terms);
    byte[] allRhs = reader.ReadBytes(rhs), allDelta = new byte[delta];
    int[] allScores = new int[scores];
    var times = new float[iterations];
    long scoreSum = 0, deltaSum = 0;
    ulong scoreHash, deltaHash;
    unsafe
    {
        fixed (int* pPrimes = primes, pRows = rows, pCols = cols, pSides = sides, pTrials = trials, pPasses = passes, pSeeds = seeds, pOffsets = allOffsets, pTerms = allTerms)
        fixed (byte* pRhs = allRhs, pDelta = allDelta)
        fixed (int* pScores = allScores)
        {
            for (int warmup = 0; warmup < 3; warmup++)
                Check(FieldReplay.Batch(systems, pPrimes, pRows, pCols, pSides, pTrials, pPasses, (uint*)pSeeds, pOffsets, pTerms, pRhs, pDelta, pScores, out _));
            for (int trial = 0; trial < iterations; trial++)
            {
                int status = FieldReplay.Batch(systems, pPrimes, pRows, pCols, pSides, pTrials, pPasses, (uint*)pSeeds, pOffsets, pTerms, pRhs, pDelta, pScores, out float ms);
                Check(status);
                times[trial] = ms;
            }
        }
        fixed (int* pScores = allScores)
        fixed (byte* pDelta = allDelta)
        {
            for (int i = 0; i < allScores.Length; i++)
                scoreSum += pScores[i];
            for (int i = 0; i < allDelta.Length; i++)
                deltaSum += pDelta[i];
        }
        // FNV-1a over every output byte, so identical sums cannot hide a differing entry.
        scoreHash = 14695981039346656037;
        foreach (int value in allScores)
        { scoreHash ^= (ulong)value; scoreHash *= 1099511628211; }
        deltaHash = 14695981039346656037;
        foreach (byte value in allDelta)
        { deltaHash ^= value; deltaHash *= 1099511628211; }
    }
    Array.Sort(times);
    // --dump <prefix> also writes the raw outputs for a block-by-block comparison.
    if (dump != null)
    {
        using var output = new BinaryWriter(new FileStream($"{dump}-{Path.GetFileNameWithoutExtension(path)}.bin", FileMode.Create));
        output.Write(allScores.Length);
        foreach (int value in allScores)
            output.Write(value);
        output.Write(allDelta.Length);
        output.Write(allDelta);
    }
    results.Add(new
    {
        file = Path.GetFileName(path),
        systems,
        terms,
        trials = trials[0],
        ranks = cols.Distinct().ToArray(),
        sides = sides[0],
        primes = primes.Distinct().ToArray(),
        blocks = Enumerable.Range(0, systems).Sum(s => trials[s] * sides[s]),
        minMs = times[0],
        medianMs = times[iterations / 2],
        meanMs = times.Average(),
        maxMs = times[^1],
        scoreSum,
        deltaSum,
        scoreHash = scoreHash.ToString("x16"),
        deltaHash = deltaHash.ToString("x16")
    });
}
Console.WriteLine(JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));

string? Option(string name)
{
    int at = Array.IndexOf(args, name);
    return at >= 0 && at + 1 < args.Length ? args[at + 1] : null;
}
int[] Ints(BinaryReader reader, int count) => MemoryMarshal.Cast<byte, int>(reader.ReadBytes(checked(count * 4))).ToArray();
void Check(int status) { if (status != 0) throw new InvalidOperationException($"field_modes_batch returned {status}"); }

internal static unsafe partial class FieldReplay
{
    [LibraryImport("matrix_field", EntryPoint = "field_modes_batch")]
    internal static partial int Batch(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        uint* seeds, int* allOffsets, int* allTerms, byte* allRhs, byte* allDelta, int* allScores, out float ms);
}
