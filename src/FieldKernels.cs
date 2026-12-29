using System.Runtime.InteropServices;

namespace MatrixMath;

internal static unsafe partial class FieldKernels
{
    [LibraryImport("matrix_field", EntryPoint = "field_modes_timed")]
    internal static partial int FieldModes(int prime, int rows, int cols, int sides, int trials, int passes,
        uint seed, int* offsets, int* terms, byte* rhs, byte* delta, int* scores, out float ms);

    [LibraryImport("matrix_field", EntryPoint = "field_modes_batch")]
    private static partial int Native(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        uint* seeds, int* allOffsets, int* allTerms, byte* allRhs, byte* allDelta, int* allScores, out float ms);

    [LibraryImport("matrix_field", EntryPoint = "field_modes_top")]
    private static partial int NativeTop(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        int* keep, uint* seeds, int* allOffsets, int* allTerms, byte* allRhs,
        byte* outDelta, int* outScores, int* outCounts, out float ms);

    // MATRIX_FIELD_CAPTURE=<directory> records the first 32 batches before their launch.
    // tools/KernelReplay.cs replays the files through field_modes_batch.
    private static readonly string? CaptureDirectory =
        Environment.GetEnvironmentVariable("MATRIX_FIELD_CAPTURE") is { } dir && !string.IsNullOrWhiteSpace(dir) ? dir : null;
    private static int captured;

    internal static int FieldModesBatch(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        uint* seeds, int* allOffsets, int* allTerms, byte* allRhs, byte* allDelta, int* allScores, out float ms)
    {
        if (CaptureDirectory != null && Volatile.Read(ref captured) < 32)
            Capture(count, primes, rows, cols, sides, trials, passes, seeds, allOffsets, allTerms, allRhs);
        return Native(count, primes, rows, cols, sides, trials, passes, seeds, allOffsets, allTerms, allRhs, allDelta, allScores, out ms);
    }

    internal static int FieldModesTop(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        int* keep, uint* seeds, int* allOffsets, int* allTerms, byte* allRhs,
        byte* outDelta, int* outScores, int* outCounts, out float ms)
    {
        if (CaptureDirectory != null && Volatile.Read(ref captured) < 32)
            Capture(count, primes, rows, cols, sides, trials, passes, seeds, allOffsets, allTerms, allRhs);
        return NativeTop(count, primes, rows, cols, sides, trials, passes, keep, seeds, allOffsets, allTerms, allRhs, outDelta, outScores, outCounts, out ms);
    }

    // Counts come first so that a replay allocates the outputs without the caller's metadata.
    private static void Capture(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        uint* seeds, int* allOffsets, int* allTerms, byte* allRhs)
    {
        int index = Interlocked.Increment(ref captured) - 1;
        if (index >= 32)
            return;
        int totalOffsets = 0, totalTerms = 0, totalScores = 0, totalDelta = 0, totalRhs = 0;
        for (int s = 0; s < count; s++)
        {
            totalTerms += allOffsets[totalOffsets + cols[s]];
            totalScores += trials[s] * sides[s];
            totalDelta += trials[s] * sides[s] * cols[s];
            totalRhs += rows[s] * sides[s];
            totalOffsets += cols[s] + 1;
        }
        string target = CaptureDirectory!;
        Directory.CreateDirectory(target);
        using var writer = new BinaryWriter(new FileStream(Path.Combine(target, $"field-{index:D3}.bin"), FileMode.Create));
        foreach (int size in new[] { count, totalOffsets, totalTerms, totalScores, totalDelta, totalRhs })
            writer.Write(size);
        Ints(writer, primes, count);
        Ints(writer, rows, count);
        Ints(writer, cols, count);
        Ints(writer, sides, count);
        Ints(writer, trials, count);
        Ints(writer, passes, count);
        Ints(writer, (int*)seeds, count);
        Ints(writer, allOffsets, totalOffsets);
        Ints(writer, allTerms, totalTerms);
        writer.BaseStream.Write(new ReadOnlySpan<byte>(allRhs, totalRhs));
    }

    private static void Ints(BinaryWriter writer, int* values, int count) =>
        writer.BaseStream.Write(MemoryMarshal.AsBytes(new ReadOnlySpan<int>(values, count)));
}
