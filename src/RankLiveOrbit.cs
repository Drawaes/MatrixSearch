using System.Buffers;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class RankGpu
{
    [LibraryImport("matrix_discovery", EntryPoint = "polish_projected_matched")]
    internal static unsafe partial int ProjectedMatched(double* data, double* stats, int rank, int count, int steps,
        int history, out float ms, int dim, int* offsets, int* index, double* weights, double fraction);

    internal sealed partial record LiveTemplate(int Rank, int Dim, double[] Seed, int[] Offsets, int[] Index, double[] Weights)
    {
        public static LiveTemplate Read(string label, int rank)
        {
            using var input = File.OpenRead($"tools/Discovery/GpuCatalog/templates/{label}.br");
            using var br = new BrotliStream(input, System.IO.Compression.CompressionMode.Decompress);
            var t = JsonSerializer.Deserialize<LiveTemplate>(br)!;
            int n = rank * 48;
            if (t.Rank != rank || t.Dim < 1 || t.Dim > n || t.Seed.Length != n || t.Offsets.Length != 1 + n + t.Dim ||
                t.Offsets[0] != 0 || t.Offsets[^1] != t.Index.Length || t.Index.Length != t.Weights.Length ||
                !double.IsFinite(Loss(t.Seed)))
                throw new InvalidDataException(label);
            for (int i = 0; i < t.Offsets.Length - 1; i++)
            {
                if (t.Offsets[i] > t.Offsets[i + 1])
                    throw new InvalidDataException(label);
                for (int h = t.Offsets[i]; h < t.Offsets[i + 1]; h++)
                    if ((uint)t.Index[h] >= (uint)(i < t.Dim ? n : t.Dim) || !double.IsFinite(t.Weights[h]))
                        throw new InvalidDataException(label);
            }
            t.Check(t.Seed);
            return t;
        }
        private void Project(ReadOnlySpan<double> f, Span<double> result)
        {
            Span<double> y = stackalloc double[Dim];
            y.Clear();
            for (int i = 0; i < Dim; i++)
                for (int k = Offsets[i]; k < Offsets[i + 1]; k++)
                    y[i] += f[Index[k]] * Weights[k];
            for (int i = 0; i < f.Length; i++)
            {
                double z = 0;
                for (int k = Offsets[Dim + i]; k < Offsets[Dim + i + 1]; k++)
                    z += y[Index[k]] * Weights[k];
                result[i] = z;
            }
        }
        private static bool InSpan(double value, double projected) =>
            double.IsFinite(value) && double.IsFinite(projected) && Math.Abs(value - projected) <= 1e-7 * (1 + Math.Abs(projected));

        private void Check(double[] f)
        {
            Span<double> projected = stackalloc double[f.Length];
            Project(f, projected);
            for (int i = 0; i < f.Length; i++)
                if (!InSpan(f[i], projected[i]))
                    throw new InvalidDataException("Orbit projection drift");
        }
        private static void ValidateLoss(double expected, double reported)
        {
            if (!double.IsFinite(expected) || !double.IsFinite(reported) || Math.Abs(expected - reported) > 1e-8 * (1 + expected))
                throw new InvalidDataException("Orbit tensor loss mismatch");
        }
        public (double[] Best, double Ms) Search(double[] parent, int seed)
        {
            const int count = 256, steps = 256;
            int n = Rank * 48;
            if (parent.Length != n)
                throw new InvalidDataException("Orbit parent size");
            using var batch = MemoryPool<double>.Shared.Rent(n * count);
            var data = batch.Memory.Span[..(n * count)];
            var rng = new Random(seed);
            var y = new double[Dim];
            parent.CopyTo(data);
            for (int lane = 1; lane < count; lane++)
            {
                bool restart = lane >= count / 2;
                double scale = restart ? Math.Sqrt(n * .75 / Dim) : (lane % 4) switch { 0 => .0001, 1 => .001, 2 => .02, _ => .12 };
                for (int j = 0; j < Dim; j++)
                    y[j] = (rng.NextDouble() - .5) * scale;
                for (int i = 0; i < n; i++)
                {
                    double value = restart ? 0 : parent[i];
                    for (int k = Offsets[Dim + i]; k < Offsets[Dim + i + 1]; k++)
                        value += y[Index[k]] * Weights[k];
                    data[n * lane + i] = value;
                }
            }
            return Optimize(parent, data, steps);
        }
        private unsafe (double[] Best, double Ms) Optimize(double[] parent, Span<double> data, int steps)
        {
            int n = Rank * 48, count = data.Length / n;
            var stats = new double[count * 5];
            Span<double> previous = stackalloc double[count];
            double best = Loss(parent), ms = 0;
            double[] f = (double[])parent.Clone();
            // Each call matches the penalty to its starting iterate and restarts
            // the curvature history. Compare feasible endpoints by tensor SSE
            // because each lane and stage has a different penalty coefficient.
            fixed (double* a = data, b = stats, w = Weights)
            fixed (int* o = Offsets, ix = Index)
                for (int stage = 0; stage < 2; stage++)
                {
                    double fraction = stage == 0 ? .01 : .001;
                    int rc = ProjectedMatched(a, b, Rank, count, steps, 1, out float elapsed, Dim, o, ix, w, fraction);
                    if (rc != 0)
                        throw new Exception($"CUDA orbit optimization error {rc}");
                    ms += elapsed;
                    if (stage == 0)
                        ValidateLoss(best, stats[0]);
                    int winner = -1;
                    for (int i = 0; i < count; i++)
                    {
                        if (stage != 0)
                            ValidateLoss(previous[i], stats[5 * i]);
                        double sse = stats[5 * i + 1];
                        previous[i] = sse;
                        if (!double.IsFinite(sse))
                            throw new InvalidDataException("Orbit tensor loss");
                        if (sse < best && NormRatio(data.Slice(n * i, n)) <= 4096)
                        {
                            best = sse;
                            winner = i;
                        }
                    }
                    if (winner >= 0)
                        data.Slice(n * winner, n).CopyTo(f);
                }
            Check(f);
            ValidateLoss(Loss(f), best);
            return (f, ms);
        }
    }
}
