using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;

namespace MatrixMath;

// Coefficients occupy the first columns, followed by one or more right hand sides.
// Deltas and residual counts use the CUDA layout [side, column].
/// <summary>Solves augmented systems over a small prime field and scores all right hand sides.</summary>
public static class FieldSolver
{
    /// <summary>Flattened deltas in side-major order and the residual count per side.</summary>
    public sealed record Solution(int[] Delta, int[] Scores)
    {
        /// <summary>Total number of unsatisfied scalar equations.</summary>
        public int Errors => Scores.Sum();
    }

    /// <summary>Counts unsatisfied equations on each side of the original system.</summary>
    public static int[] Score(PrimeField field, int[][] rows, int cols, int[] delta)
    {
        int[] scores = new int[rows[0].Length - cols];
        foreach (var row in rows)
            for (int s = 0; s < scores.Length; s++)
            {
                int v = row[cols + s];
                int offset = s * cols, j = 0;
                if (Vector.IsHardwareAccelerated && cols >= Vector<int>.Count)
                {
                    var products = Vector<int>.Zero;
                    for (; j <= cols - Vector<int>.Count; j += Vector<int>.Count)
                        products += new Vector<int>(row, j) * new Vector<int>(delta, offset + j);
                    v -= Vector.Sum(products);
                }
                for (; j < cols; j++)
                    v -= row[j] * delta[offset + j];
                if (v % field.P != 0)
                    scores[s]++;
            }
        return scores;
    }

    /// <summary>Solves a randomized independent subset with free variables zero, then scores the full system.</summary>
    public static Solution Solve(PrimeField field, int[][] rows, int cols, Random rng)
    {
        int sides = rows[0].Length - cols;
        var work = rows.Where(row => row.AsSpan(0, cols).ContainsAnyExcept(0)).Select(row => row.ToArray()).ToArray();
        rng.Shuffle(work);
        var pivots = field.Pivots(work, cols);
        int[] delta = new int[cols * sides];
        for (int j = 0; j < pivots.Length; j++)
            for (int s = 0; s < sides; s++)
                delta[s * cols + pivots[j]] = work[j][cols + s];
        return new(delta, Score(field, rows, cols, delta));
    }

    private static readonly Lazy<nint> Native = new(() =>
    {
        string library = OperatingSystem.IsWindows() ? "matrix_field.dll" : "libmatrix_field.so";
        string path = Path.GetFullPath(Path.Combine("bin", library));
        nint handle = NativeLibrary.Load(path);
        NativeLibrary.SetDllImportResolver(typeof(FieldSolver).Assembly,
            (name, _, _) => name == "matrix_field" ? handle : 0);
        return handle;
    });

    /// <summary>Returns up to eight distinct CUDA proposals in score order after CPU replay.</summary>
    public static unsafe List<Solution> Shortlist(PrimeField field, int[][] rows, int cols, int trials, Random rng)
    {
        if (rows.Length is < 1 or > 4096 || cols is < 1 or > 384 || trials is < 1 or > 131072 ||
            field.P is not (7 or 11 or 13))
            throw new ArgumentException("Unsupported CUDA dimensions or field");
        int sides = rows[0].Length - cols;
        if (sides is < 1 or > 16)
            throw new ArgumentException("Invalid augmented matrix");
        Span<int> offsets = stackalloc int[cols + 1];
        int[] terms = PackColumns(field, rows, cols, sides, offsets);
        if (terms.Length == 0)
            return [];
        int scoreCount = sides * trials;
        int deltaLength = cols * scoreCount;
        byte[] rhs = GC.AllocateUninitializedArray<byte>(sides * rows.Length);
        for (int s = 0; s < sides; s++)
            for (int i = 0; i < rows.Length; i++)
                rhs[s * rows.Length + i] = (byte)rows[i][cols + s];

        _ = Native.Value;
        int[] costs = ArrayPool<int>.Shared.Rent(scoreCount);
        byte[] deltas = ArrayPool<byte>.Shared.Rent(deltaLength);
        try
        {
            fixed (int* off = offsets, nz = terms, score = costs)
            fixed (byte* b = rhs, d = deltas)
            {
                int rc = FieldKernels.FieldModes(field.P, rows.Length, cols, sides, trials, 2, (uint)rng.NextInt64(1L << 32),
                    off, nz, b, d, score, out _);
                if (rc != 0)
                    throw new InvalidOperationException($"CUDA field modes returned {rc}");
            }
            return ReplayShortlist(field, rows, cols, deltas.AsSpan(0, deltaLength), costs.AsSpan(0, scoreCount));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(deltas);
            ArrayPool<int>.Shared.Return(costs);
        }
    }

    // The device reads the nonzero rows of each column in ascending row order.
    internal static int[] PackColumns(PrimeField field, int[][] rows, int cols, int sides, Span<int> offsets)
    {
        offsets.Clear();
        foreach (int[] row in rows)
        {
            if (row.Length != cols + sides || row.AsSpan().ContainsAnyExceptInRange(0, field.P - 1))
                throw new ArgumentException("Invalid augmented matrix");
            for (int j = 0; j < cols; j++)
                if (row[j] != 0)
                    offsets[j + 1]++;
        }
        for (int j = 0; j < cols; j++)
            offsets[j + 1] += offsets[j];
        if (offsets[cols] == 0)
            return [];

        Span<int> next = stackalloc int[cols];
        offsets[..cols].CopyTo(next);
        Span<int> packed = stackalloc int[field.P];
        for (int v = 1; v < packed.Length; v++)
            packed[v] = 16 * v + field.Inverse(v);
        int[] terms = GC.AllocateUninitializedArray<int>(offsets[cols]);
        for (int i = 0; i < rows.Length; i++)
        {
            int[] row = rows[i];
            for (int j = 0; j < cols; j++)
                if (row[j] != 0)
                    terms[next[j]++] = 256 * i + packed[row[j]];
        }
        return terms;
    }

    internal static List<Solution> ReplayShortlist(PrimeField field, int[][] rows, int cols,
        ReadOnlySpan<byte> deltas, ReadOnlySpan<int> costs)
    {
        int sides = rows[0].Length - cols, width = cols * sides;
        Span<(int Trial, int Cost)> best = stackalloc (int, int)[8];
        int count = 0;
        for (int k = 0; k < costs.Length / sides; k++)
        {
            int total = 0;
            foreach (int cost in costs.Slice(k * sides, sides))
                total += cost;
            if (count == best.Length && total >= best[^1].Cost)
                continue;

            // Compare packed deltas before expanding. An earlier equal-cost trial
            // wins every tie, including the tie at the eighth distinct result.
            var candidate = deltas.Slice(k * width, width);
            int match = 0;
            while (match < count && !candidate.SequenceEqual(deltas.Slice(best[match].Trial * width, width)))
                match++;
            if (match < count && best[match].Cost <= total)
                continue;

            // Replace a more expensive duplicate in place or evict the worst trial.
            int pos = Math.Min(match, best.Length - 1);
            while (pos > 0 && best[pos - 1].Cost > total)
            {
                best[pos] = best[pos - 1];
                pos--;
            }
            best[pos] = (k, total);
            if (match == count && count < best.Length)
                count++;
        }

        List<Solution> result = new(count);
        foreach (var (trial, _) in best[..count])
        {
            int[] delta = new int[width];
            var source = deltas.Slice(trial * width, width);
            for (int j = 0; j < source.Length; j++)
                delta[j] = source[j];
            var scores = Score(field, rows, cols, delta);
            if (!costs.Slice(trial * sides, sides).SequenceEqual(scores))
                throw new InvalidDataException("CUDA residual replay");
            result.Add(new(delta, scores));
        }
        return result;
    }
}
