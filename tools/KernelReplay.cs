#:property PublishAot=false
#:property AllowUnsafeBlocks=true
using System.Runtime.InteropServices;
using System.Text.Json;

// Replays batches recorded by the MATRIX_FIELD_CAPTURE and MATRIX_DEFECT_CAPTURE hooks and
// reports the CUDA event time of each call. Outputs are reduced to hashes, so two builds of a
// library can be compared for identical results.
//   dotnet run --file tools/KernelReplay.cs -- <field|defect> <capture directory> --library <directory or file> [--iterations 40] [--only field-003]
if (args.Length < 2 || args[0] is not ("field" or "defect") || args[1].StartsWith("--"))
    throw new ArgumentException("Usage: KernelReplay <field|defect> <capture directory> --library <directory or file> [--iterations N] [--only file] [--dump prefix]");
string kind = args[0], directory = args[1], libraryName = kind == "field" ? "matrix_field" : "matrix_discovery";
string? library = Option("--library") ?? throw new ArgumentException($"Pass --library with {libraryName} or its directory");
if (Directory.Exists(library))
    library = Path.Combine(library, OperatingSystem.IsWindows() ? libraryName + ".dll" : "lib" + libraryName + ".so");
if (!File.Exists(library)) throw new FileNotFoundException("CUDA library not found", library);
NativeLibrary.SetDllImportResolver(typeof(Replay).Assembly, (name, _, _) => name == libraryName ? NativeLibrary.Load(library) : 0);

int iterations = Option("--iterations") is { } count ? int.Parse(count) : 40;
string? only = Option("--only"), dump = Option("--dump");
var results = new List<Dictionary<string, object?>>();
string[] files = Directory.Exists(directory) ? Directory.EnumerateFiles(directory, kind + "-*.bin").Order(StringComparer.Ordinal).ToArray() : [];
Console.Error.WriteLine($"{Path.GetFullPath(directory)}: {files.Length} {kind} batches, {Path.GetFullPath(library)}");
foreach (string path in files)
{
    if (only != null && Path.GetFileName(path) != only) continue;
    using var reader = new BinaryReader(File.OpenRead(path));
    var times = new float[iterations];
    var row = new Dictionary<string, object?> { ["file"] = Path.GetFileName(path) };
    unsafe
    {
        if (kind == "field")
        {
            int systems = reader.ReadInt32(), offsets = reader.ReadInt32(), terms = reader.ReadInt32();
            int scores = reader.ReadInt32(), delta = reader.ReadInt32(), rhs = reader.ReadInt32();
            int[] primes = Ints(reader, systems), rows = Ints(reader, systems), cols = Ints(reader, systems), sides = Ints(reader, systems);
            int[] trials = Ints(reader, systems), passes = Ints(reader, systems), seeds = Ints(reader, systems);
            int[] allOffsets = Ints(reader, offsets), allTerms = Ints(reader, terms);
            byte[] allRhs = reader.ReadBytes(rhs), allDelta = new byte[delta];
            int[] allScores = new int[scores];
            long scoreSum = 0, deltaSum = 0;
            ulong scoreHash, deltaHash;
            fixed (int* pPrimes = primes, pRows = rows, pCols = cols, pSides = sides, pTrials = trials, pPasses = passes, pSeeds = seeds, pOffsets = allOffsets, pTerms = allTerms)
            fixed (byte* pRhs = allRhs, pDelta = allDelta)
            fixed (int* pScores = allScores)
            {
                for (int warmup = 0; warmup < 3; warmup++)
                    Check(Replay.Field(systems, pPrimes, pRows, pCols, pSides, pTrials, pPasses, (uint*)pSeeds, pOffsets, pTerms, pRhs, pDelta, pScores, out _));
                for (int trial = 0; trial < iterations; trial++)
                {
                    int status = Replay.Field(systems, pPrimes, pRows, pCols, pSides, pTrials, pPasses, (uint*)pSeeds, pOffsets, pTerms, pRhs, pDelta, pScores, out float ms);
                    Check(status);
                    times[trial] = ms;
                }
            }
            fixed (int* pScores = allScores)
            fixed (byte* pDelta = allDelta)
            {
                for (int i = 0; i < allScores.Length; i++) scoreSum += pScores[i];
                for (int i = 0; i < allDelta.Length; i++) deltaSum += pDelta[i];
            }
            scoreHash = Hash(MemoryMarshal.AsBytes(allScores.AsSpan()));
            deltaHash = Hash(allDelta);
            if (dump != null) Write(dump, path, allScores, allDelta);
            row["systems"] = systems; row["terms"] = terms; row["trials"] = trials[0]; row["ranks"] = cols.Distinct().ToArray();
            row["sides"] = sides[0]; row["primes"] = primes.Distinct().ToArray();
            row["blocks"] = Enumerable.Range(0, systems).Sum(s => trials[s] * sides[s]);
            row["scoreSum"] = scoreSum; row["deltaSum"] = deltaSum;
            row["scoreHash"] = scoreHash.ToString("x16"); row["deltaHash"] = deltaHash.ToString("x16");
        }
        else
        {
            int p = reader.ReadInt32(), rank = reader.ReadInt32(), proposals = reader.ReadInt32();
            byte[] input = reader.ReadBytes(proposals * rank * 48);
            if (input.Length != proposals * rank * 48) throw new InvalidDataException($"{path}: truncated input");
            int[] scores = new int[3 * proposals];
            var upload = new float[iterations];
            long scoreSum = 0;
            fixed (byte* pInput = input)
            fixed (int* pScores = scores)
            {
                for (int warmup = 0; warmup < 3; warmup++)
                    Check(Replay.Defect(p, rank, proposals, pInput, pScores, out _, out _));
                for (int trial = 0; trial < iterations; trial++)
                {
                    int status = Replay.Defect(p, rank, proposals, pInput, pScores, out float ms, out float transfer);
                    Check(status);
                    times[trial] = ms;
                    upload[trial] = transfer;
                }
            }
            fixed (int* pScores = scores)
                for (int i = 0; i < scores.Length; i++) scoreSum += pScores[i];
            if (dump != null) Write(dump, path, scores, []);
            Array.Sort(upload);
            row["p"] = p; row["rank"] = rank; row["count"] = proposals; row["blocks"] = 3L * proposals;
            row["scoreSum"] = scoreSum; row["scoreHash"] = Hash(MemoryMarshal.AsBytes(scores.AsSpan())).ToString("x16");
            row["uploadMedianMs"] = upload[iterations / 2];
        }
    }
    Array.Sort(times);
    row["minMs"] = times[0]; row["medianMs"] = times[iterations / 2]; row["meanMs"] = times.Average(); row["maxMs"] = times[^1];
    results.Add(row);
}
Console.WriteLine(JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));

string? Option(string name)
{
    int at = Array.IndexOf(args, name);
    return at >= 0 && at + 1 < args.Length ? args[at + 1] : null;
}
int[] Ints(BinaryReader reader, int count) => MemoryMarshal.Cast<byte, int>(reader.ReadBytes(checked(count * 4))).ToArray();
void Check(int status) { if (status != 0) throw new InvalidOperationException($"{kind} batch returned {status}"); }
ulong Hash(ReadOnlySpan<byte> bytes)
{
    // FNV-1a over every output byte, so identical sums cannot hide a differing entry.
    ulong hash = 14695981039346656037;
    foreach (byte value in bytes) { hash ^= value; hash *= 1099511628211; }
    return hash;
}
void Write(string prefix, string path, int[] scores, byte[] delta)
{
    using var output = new BinaryWriter(new FileStream($"{prefix}-{Path.GetFileNameWithoutExtension(path)}.bin", FileMode.Create));
    output.Write(scores.Length);
    foreach (int value in scores) output.Write(value);
    output.Write(delta.Length);
    output.Write(delta);
}

internal static unsafe partial class Replay
{
    [LibraryImport("matrix_field", EntryPoint = "field_modes_batch")]
    internal static partial int Field(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        uint* seeds, int* allOffsets, int* allTerms, byte* allRhs, byte* allDelta, int* allScores, out float ms);

    [LibraryImport("matrix_discovery", EntryPoint = "discover_defect3")]
    internal static partial int Defect(int p, int rank, int count, byte* input, int* scores, out float kernelMs, out float uploadMs);
}
