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
                for (int j = 0; j < cols; j++) v -= row[j] * delta[s * cols + j];
                if (v % field.P != 0) scores[s]++;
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
            for (int s = 0; s < sides; s++) delta[s * cols + pivots[j]] = work[j][cols + s];
        return new(delta, Score(field, rows, cols, delta));
    }

    private static readonly Lazy<nint> Native = new(() =>
    {
        var path = Path.GetFullPath(Path.Combine("bin", "matrix_field.dll"));
        nint handle = NativeLibrary.Load(path);
        NativeLibrary.SetDllImportResolver(typeof(FieldSolver).Assembly,
            (name, _, _) => name == "matrix_field" ? handle : 0);
        return handle;
    });

    /// <summary>Returns up to eight distinct CUDA proposals in score order after CPU replay.</summary>
    public static unsafe List<Solution> Shortlist(PrimeField field, int[][] rows, int cols, int trials, Random rng)
    {
        if (rows.Length is < 1 or > 4096 || cols is < 1 or > 384 || trials is < 1 or > 131072 ||
            field.P is not (7 or 11 or 13)) throw new ArgumentException("Unsupported CUDA dimensions or field");
        int sides = rows[0].Length - cols;
        if (sides is < 1 or > 16 || rows.Any(row => row.Length != cols + sides || row.Any(x => x < 0 || x >= field.P)))
            throw new ArgumentException("Invalid augmented matrix");
        List<int> packed = [];
        int[] offsets = new int[cols + 1];
        for (int j = 0; j < cols; j++)
        {
            for (int i = 0; i < rows.Length; i++)
            {
                int v = rows[i][j];
                if (v != 0) packed.Add(256 * i + 16 * v + field.Inverse(v));
            }
            offsets[j + 1] = packed.Count;
        }
        if (packed.Count == 0) return [];
        int[] terms = [.. packed], costs = new int[sides * trials];
        byte[] rhs = new byte[sides * rows.Length], deltas = new byte[checked(cols * sides * trials)];
        for (int s = 0; s < sides; s++)
            for (int i = 0; i < rows.Length; i++) rhs[s * rows.Length + i] = (byte)rows[i][cols + s];
        _ = Native.Value;
        fixed (int* off = offsets, nz = terms, score = costs)
        fixed (byte* b = rhs, d = deltas)
        {
            int rc = FieldKernels.FieldModes(field.P, rows.Length, cols, sides, trials, 2, (uint)rng.NextInt64(1L << 32),
                off, nz, b, d, score, out _);
            if (rc != 0) throw new InvalidOperationException($"CUDA field modes returned {rc}");
        }
        List<Solution> result = [];
        int[] totals = new int[trials];
        for (int i = 0; i < costs.Length; i++) totals[i / sides] += costs[i];
        foreach (int k in Enumerable.Range(0, trials).OrderBy(i => totals[i]))
        {
            int[] delta = Array.ConvertAll(deltas.AsSpan(k * cols * sides, cols * sides).ToArray(), v => (int)v);
            if (result.Any(entry => entry.Delta.AsSpan().SequenceEqual(delta))) continue;
            var scores = Score(field, rows, cols, delta);
            if (!costs.AsSpan(k * sides, sides).SequenceEqual(scores)) throw new InvalidDataException("CUDA residual replay");
            result.Add(new(delta, scores));
            if (result.Count == 8) break;
        }
        return result;
    }
}
