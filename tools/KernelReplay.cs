#:property PublishAot=false
#:property AllowUnsafeBlocks=true
using System.Runtime.InteropServices;
using System.Text.Json;

// Replays batches recorded by the MATRIX_FIELD_CAPTURE, MATRIX_DEFECT_CAPTURE and
// MATRIX_WALK_CAPTURE hooks and reports the CUDA event time of each call. Outputs are reduced
// to hashes, so two builds of a library can be compared for identical results.
//   dotnet run --file tools/KernelReplay.cs -- <field|defect|walk> <capture directory> --library <directory or file> [--iterations 40] [--only field-003]
if (args.Length < 2 || args[0] is not ("field" or "defect" or "walk") || args[1].StartsWith("--"))
    throw new ArgumentException("Usage: KernelReplay <field|defect|walk> <capture directory> --library <directory or file> [--iterations N] [--only file] [--dump prefix]");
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
if (kind == "walk")
{
    WalkReplay.Run(files, iterations, only, results);
}
else foreach (string path in files)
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

// A continuing walk segment starts from device state left by the earlier calls of its thread,
// so each thread's recorded sequence is replayed in order. The library keeps that state in
// thread-local storage, which is why every pass runs on a new thread.
internal static unsafe class WalkReplay
{
    sealed record Call(int Thread, int P, int Rank, int Limit, int Steps, int Mode, int Count, int Seeds, int Logical, uint Random,
        int Rows, int Offset, int Descent, int Band, int Flags, byte[] Input, ulong[] Known, string File);

    static Call Read(string path)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        int[] head = new int[10], tail = new int[6];
        for (int i = 0; i < head.Length; i++) head[i] = reader.ReadInt32();
        uint random = reader.ReadUInt32();
        for (int i = 0; i < tail.Length; i++) tail[i] = reader.ReadInt32();
        byte[] input = reader.ReadBytes(checked(head[7] * head[2] * 3 * 48));
        var known = new ulong[tail[0] * 48];
        fixed (ulong* table = known)
            reader.BaseStream.ReadExactly(new Span<byte>((byte*)table, known.Length * sizeof(ulong)));
        return new Call(head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7], head[8], random,
            tail[0], tail[1], tail[2], tail[3], tail[4], input, known, Path.GetFileName(path));
    }

    public static void Run(string[] files, int iterations, string? only, List<Dictionary<string, object?>> results)
    {
        var calls = files.Where(f => only == null || Path.GetFileName(f) == only).Select(Read).ToList();
        // The file order is the call order within a thread; threads never share state.
        var threads = calls.GroupBy(c => c.Thread).OrderBy(g => calls.IndexOf(g.First())).ToList();
        int maxCount = calls.Count == 0 ? 0 : calls.Max(c => c.Count);
        var times = new double[calls.Count, iterations];
        var hashes = new string[calls.Count, iterations + 1, 5];
        for (int pass = 0; pass <= iterations; pass++)
        {
            Exception? failure = null;
            var thread = new Thread(() =>
            {
                try { Pass(calls, threads, maxCount, pass, times, hashes); }
                catch (Exception e) { failure = e; }
            });
            thread.Start();
            thread.Join();
            if (failure != null) throw new InvalidOperationException($"walk replay pass {pass} failed", failure);
        }
        string[] parts = ["outputs", "packed states", "stats", "index", "counters"];
        for (int i = 0; i < calls.Count; i++)
        {
            var c = calls[i];
            var differing = Enumerable.Range(1, 4).Where(k => Enumerable.Range(0, iterations + 1).Any(p => hashes[i, p, k] != hashes[i, 0, k])).Select(k => parts[k]).ToArray();
            if (differing.Length > 0) throw new InvalidOperationException($"{c.File}: {string.Join(", ", differing)} differ between passes");
            var sorted = Enumerable.Range(0, iterations).Select(t => times[i, t]).Order().ToArray();
            results.Add(new Dictionary<string, object?> { ["file"] = c.File, ["p"] = c.P, ["rank"] = c.Rank, ["mode"] = c.Mode, ["count"] = c.Count, ["steps"] = c.Steps,
                ["thread"] = c.Thread, ["scoreHash"] = hashes[i, 0, 0], ["uploadMedianMs"] = 0.0, ["minMs"] = sorted[0], ["medianMs"] = sorted[iterations / 2],
                ["meanMs"] = sorted.Average(), ["maxMs"] = sorted[^1] });
        }
    }

    static void Pass(List<Call> calls, List<IGrouping<int, Call>> threads, int maxCount, int pass, double[,] times, string[,,] hashes)
    {
        byte[] output = new byte[maxCount * 192 * 48];
        int[] stats = new int[maxCount * 9];
        foreach (var sequence in threads)
            foreach (var c in sequence)
            {
                int words = (c.Rows + 31) / 32, indices = c.Count + 33 + words;
                int count = (c.Flags & 2) != 0 ? 34 + c.Rows + c.Count + ((c.Band & 4) != 0 ? 3 : 0) : 0;
                int early = (c.Flags & 4) != 0 ? 32 * 144 * 48 : 0, moves = (c.Flags & 8) != 0 ? c.Steps : 0;
                int[] index = new int[indices], events = new int[count];
                uint[] metrics = new uint[(c.Flags & 1) != 0 ? 6 : 0], trace = new uint[moves];
                byte[] snapshots = new byte[early];
                float ms;
                fixed (byte* x = c.Input, y = output, e = snapshots)
                fixed (int* z = stats, slots = index, detail = events)
                fixed (ulong* known = c.Known)
                fixed (uint* m = metrics, t = trace)
                {
                    int rc = Replay.Walk(c.P, c.Rank, c.Limit, c.Steps, c.Mode, c.Count, c.Seeds, c.Random, x, y, z, out ms, slots,
                        known, c.Rows, c.Offset, c.Descent, m, c.Band, c.Logical, detail, e, t);
                    if (rc != 0) throw new InvalidOperationException($"{c.File}: walk returned {rc}");
                }
                // Only what this call determines takes part in the hash. Packed slots and
                // snapshots keep whatever an earlier call left in them, the hit IDs come out
                // in atomicAdd order, and the snapshot winners and first-return positions
                // depend on which walk gets there first.
                ulong packed = 14695981039346656037;
                if (c.Logical >= 0) packed = Digest(packed, output.AsSpan(0, 3 * stats[0] * 48));
                else
                    for (int slot = 0; slot < 32 + index[0]; slot++)
                        if (index[1 + slot] >= 0 && (slot >= 32 || stats[9 * index[1 + slot]] > 47))
                            packed = Digest(packed, output.AsSpan(192 * slot * 48, 3 * stats[9 * index[1 + slot]] * 48));
                ulong statHash = Digest(14695981039346656037, MemoryMarshal.AsBytes<int>(stats.AsSpan(0, c.Count * 9)));
                ulong indexHash = Digest(14695981039346656037, MemoryMarshal.AsBytes<int>(index.AsSpan(0, 33)));
                indexHash = Digest(indexHash, MemoryMarshal.AsBytes<int>(index.AsSpan(c.Count + 33, words)));
                var hits = index.AsSpan(33, index[0]).ToArray(); Array.Sort(hits);
                indexHash = Digest(indexHash, MemoryMarshal.AsBytes<int>(hits));
                ulong counters = 14695981039346656037;
                if (metrics.Length > 0) counters = Digest(counters, MemoryMarshal.AsBytes<uint>(metrics));
                if (events.Length > 0)
                {
                    counters = Digest(counters, MemoryMarshal.AsBytes<int>(events.AsSpan(0, 2)));
                    counters = Digest(counters, MemoryMarshal.AsBytes<int>(events.AsSpan(34 + c.Rows, c.Count)));
                    if ((c.Band & 4) != 0) counters = Digest(counters, MemoryMarshal.AsBytes<int>(events.AsSpan(34 + c.Rows + c.Count, 3)));
                }
                if (trace.Length > 0) counters = Digest(counters, MemoryMarshal.AsBytes<uint>(trace));
                ulong hash = Digest(packed, MemoryMarshal.AsBytes<ulong>(new[] { statHash, indexHash, counters }));
                int at = calls.IndexOf(c);
                var parts = new[] { hash, packed, statHash, indexHash, counters };
                for (int k = 0; k < parts.Length; k++) hashes[at, pass, k] = parts[k].ToString("x16");
                if (pass > 0) times[at, pass - 1] = ms;
            }
    }

    static ulong Digest(ulong hash, ReadOnlySpan<byte> bytes)
    {
        foreach (byte value in bytes) { hash ^= value; hash *= 1099511628211; }
        return hash;
    }
}

internal static unsafe partial class Replay
{
    [LibraryImport("matrix_field", EntryPoint = "field_modes_batch")]
    internal static partial int Field(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        uint* seeds, int* allOffsets, int* allTerms, byte* allRhs, byte* allDelta, int* allScores, out float ms);

    [LibraryImport("matrix_discovery", EntryPoint = "discover_defect3")]
    internal static partial int Defect(int p, int rank, int count, byte* input, int* scores, out float kernelMs, out float uploadMs);

    [LibraryImport("matrix_discovery", EntryPoint = "discover_walk_capture")]
    internal static partial int Walk(int p, int rank, int limit, int steps, int mode, int count, int seeds, uint random, byte* input,
        byte* output, int* stats, out float ms, int* index, ulong* known, int rows, int offset, int descent, uint* metrics,
        int band, int logical, int* events, byte* early, uint* trace);
}
