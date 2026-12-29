using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

internal static partial class LiveSchedule
{
    private static readonly double[] Target = Array.ConvertAll(Formulas.Target(4), x => (double)x);

    // Each product stores U, V and W consecutively. W uses column * 4 + row.
    internal static double[] Refine(double[] factors, int seed)
    {
        if (factors.Length is not (46 * 48 or 47 * 48))
            throw new ArgumentException("Expected 46 or 47 products of three 16-vectors.", nameof(factors));

        double[] start = [.. factors];
        for (int i = 0; i < start.Length; i++)
            if (!double.IsFinite(start[i]))
                start[i] = 0;

        var search = new Search(start);
        if (search.InitialError > 0)
        {
            // Keep close fits in their original gauge. The tier trials favored
            // direct LM or correction-only continuation on most checkpoints.
            int fold = (int)((uint)seed % 5);
            Path path = Path.Polish;
            if (search.InitialError >= .1)
                new Als(search).Explore(start, fold);
            else if (search.Rank == 46)
                path = (seed & 1) == 0 ? Path.Direct : Path.Ramp;
            else
                path = fold switch { 0 => Path.Predict, 1 or 2 => Path.Direct, _ => Path.Ramp };
            if (!search.Expired)
                new Lm(search).Refine(path);
        }
        return search.Best;
    }

    private sealed class Search
    {
        private readonly long started = Stopwatch.GetTimestamp();
        internal bool Expired => Stopwatch.GetElapsedTime(started).TotalMilliseconds >= 850;
        internal readonly int Rank;
        internal readonly double[] Best;
        private readonly double[] image = new double[4096];
        internal readonly double InitialError;
        private double bestScore;

        internal Search(double[] start)
        {
            Rank = start.Length / 48;
            Best = new double[start.Length];
            var initial = Measure(start);
            // An overflowing input has no usable baseline. Leave the finite
            // zero decomposition in Best and skip the numerical solves.
            if (double.IsFinite(initial.Error + initial.Ratio))
            {
                start.CopyTo(Best, 0);
                InitialError = initial.Error;
                bestScore = Score(initial);
            }
        }

        private double Score((double Error, double Ratio) m) =>
            Rank == 46 ? m.Error * Math.Sqrt(Math.Max(1, m.Ratio / 24)) : m.Error;

        private (double Error, double Ratio) Measure(double[] x)
        {
            Map(x, image);
            double ratio = 0;
            for (int k = 0; k < x.Length; k += 48)
                ratio += Weight(x, k);
            return (Math.Sqrt(Loss(image, Target)) / 8, ratio / 8);
        }

        // Compare all trials against full multiplication, including intermediate
        // LM targets. Rank 46 also pays for cancellation above R = 24.
        internal (double Error, double Ratio) Consider(double[] x)
        {
            var metrics = Measure(x);
            double score = Score(metrics);
            if (metrics.Error <= InitialError && score < bestScore && double.IsFinite(metrics.Ratio))
            {
                bestScore = score;
                x.CopyTo(Best, 0);
            }
            return metrics;
        }

        internal double TrialLoss(double[] x, double[] goal)
        {
            Consider(x);
            return Loss(image, goal);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Dot(double[] x, int i, double[] y, int j)
    {
        var sum = Vector256.LoadUnsafe(ref x[i]) * Vector256.LoadUnsafe(ref y[j]);
        sum += Vector256.LoadUnsafe(ref x[i + 4]) * Vector256.LoadUnsafe(ref y[j + 4]);
        sum += Vector256.LoadUnsafe(ref x[i + 8]) * Vector256.LoadUnsafe(ref y[j + 8]);
        sum += Vector256.LoadUnsafe(ref x[i + 12]) * Vector256.LoadUnsafe(ref y[j + 12]);
        return Vector256.Sum(sum);
    }

    private static double Weight(double[] x, int k) =>
        Math.Sqrt(Dot(x, k, x, k) * Dot(x, k + 16, x, k + 16) * Dot(x, k + 32, x, k + 32));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Add(double[] y, int i, double scale, double[] x, int j)
    {
        var w = Vector512.Create(scale);
        (Vector512.LoadUnsafe(ref y[i]) + w * Vector512.LoadUnsafe(ref x[j])).StoreUnsafe(ref y[i]);
        (Vector512.LoadUnsafe(ref y[i + 8]) + w * Vector512.LoadUnsafe(ref x[j + 8])).StoreUnsafe(ref y[i + 8]);
    }

    private static void Map(double[] x, double[] image)
    {
        Array.Clear(image);
        for (int k = 0; k < x.Length; k += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    Add(image, 256 * i + 16 * j, x[k + i] * x[k + 16 + j], x, k + 32);
    }

    private static double Loss(double[] image, double[] target)
    {
        double loss = 0;
        for (int i = 0; i < image.Length; i++)
        {
            double d = image[i] - target[i];
            loss += d * d;
        }
        return loss;
    }
}
