using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        private sealed record RationalPath(int[] Den, int[][][][] Num, int Fixed = 0);
        private sealed record MovingChart(int Fixed, int[][][][] Directions);
        private sealed record AffineData(int[][][] Base, int[][][][][] Charts, RationalPath[] Curves,
            MovingChart[]? MovingCharts = null, RationalPath[]? MovingCurves = null);
        private static readonly Lazy<AffineData> Affine = new(() =>
            JsonSerializer.Deserialize<AffineData>(SolverTables.ReadBytes("RankAffine.json",
                "9499645F791D6016804DA776D52671FD18A6C4B38F39F6AB171942D735975194"))!);
        public long AffineBatches { get; set; }
        public long AffineSamples { get; set; }
        public long AffineDrops { get; set; }
        public long CurveSamples { get; set; }
        public long MovingCurveSamples { get; set; }
        public long CurvePoles { get; set; }

        internal static int PathCount => Affine.Value.Curves.Length;
        internal static int MovingPathCount => Affine.Value.MovingCurves?.Length ?? 0;

        private static int[]? EvaluatePath(AffineData data, RationalPath path, int value, int p)
        {
            // Evaluate homogeneous polynomials at value + h, or at
            // (1 : h) when value == p. Track the first nonzero coefficient
            // of EACH leg. Opposite valuations cancel product by product.
            int fixedAxis = path.Fixed;
            int a0 = fixedAxis == 0 ? 1 : 0, a1 = fixedAxis == 2 ? 1 : 2;
            int n = path.Den.Length;
            int[] weights = new int[n * n];
            if (value == p)
            {
                for (int k = 0; k < n; k++)
                    weights[k * n + n - 1 - k] = 1;
            }
            else
            {
                weights[0] = 1;
                for (int k = 1; k < n; k++)
                    for (int h = 0; h <= k; h++)
                        weights[h * n + k] = (weights[h * n + k - 1] * value +
                        (h == 0 ? 0 : weights[(h - 1) * n + k - 1])) % p;
            }
            int den = 0, order = -1;
            while (den == 0 && ++order < n)
                for (int k = 0; k < n; k++)
                    den = Mod(den + (long)weights[order * n + k] * path.Den[k], p);
            if (den == 0)
                return null;
            int inv = Reciprocal(den, p), scale = Reciprocal(256 % p, p);
            int[] x = new int[48 * Width];
            for (int t = 0; t < 48; t++)
            {
                for (int i = 0; i < 16; i++)
                    x[t * Width + 16 * fixedAxis + i] = Mod(data.Base[fixedAxis][t][i] * scale, p);
                int valuation = -2 * order;
                for (int a = 0; a < 2; a++)
                {
                    int legAxis = a == 0 ? a0 : a1;
                    var leg = x.AsSpan(t * Width + 16 * legAxis, 16);
                    int h = 0;
                    for (; h < n; h++)
                    {
                        for (int k = 0; k < n; k++)
                            if (weights[h * n + k] != 0)
                                for (int i = 0; i < 16; i++)
                                    leg[i] = Mod(leg[i] + (long)weights[h * n + k] * path.Num[k][a][t][i], p);
                        if (leg.ContainsAnyExcept(0))
                            break;
                    }
                    for (int i = 0; i < 16; i++)
                        leg[i] = leg[i] * inv % p;
                    valuation += h;
                    if (h == n)
                    {
                        valuation = 1;
                        break;
                    }
                }
                if (valuation < 0)
                    return null;
                if (valuation > 0)
                    x.AsSpan(t * Width, Width).Clear();
            }
            return x;
        }

        internal static int[]? SpecializePath(int index, int value, int p) =>
            EvaluatePath(Affine.Value, Affine.Value.Curves[index], value, p);

        internal static int[]? SpecializeMovingPath(int index, int value, int p) =>
            EvaluatePath(Affine.Value, Affine.Value.MovingCurves![index], value, p);

        // Search the entire 48-column paired matrix in each orientation,
        // including relations between different coplanar blocks.
        internal static int[] ReduceAffine(int[] x, int p)
        {
            var search = new DependencySearch(p);
            while (search.Analyze(x, false).Relations.FirstOrDefault() is { } relation)
            {
                int drop = Array.FindIndex(relation.Coefficients, v => v != 0);
                x = search.Collapse(x, relation, drop);
            }
            return x;
        }

        internal int[][] AffineStarts(int p, int count, Random rng)
        {
            var data = Affine.Value;
            int inv = Reciprocal(256 % p, p);
            List<int[]> bank = [];
            for (int attempt = 0; bank.Count < Math.Min(12, count) && attempt < 48; attempt++)
            {
                int[] x;
                int mode = attempt % 4;
                if (mode == 1 && MovingPathCount > 0)
                {
                    var sample = SpecializeMovingPath((int)(MovingCurveSamples++ % MovingPathCount), rng.Next(1, p + 1), p);
                    if (sample == null)
                    {
                        CurvePoles++;
                        continue;
                    }
                    x = sample;
                }
                else if (mode == 2 && PathCount > 0)
                {
                    var sample = SpecializePath((int)(CurveSamples++ % PathCount), rng.Next(1, p + 1), p);
                    if (sample == null)
                    {
                        CurvePoles++;
                        continue;
                    }
                    x = sample;
                }
                else if (mode == 3 && data.MovingCharts is { Length: > 0 } mCharts)
                {
                    var mc = mCharts[AffineSamples++ % mCharts.Length];
                    int a0 = mc.Fixed == 0 ? 1 : 0, a1 = mc.Fixed == 2 ? 1 : 2;
                    int[] point = mc.Directions.Select(_ => rng.Next(p)).ToArray();
                    x = new int[48 * Width];
                    for (int t = 0; t < 48; t++)
                        for (int j = 0; j < Width; j++)
                        {
                            int a = j / 16, i = j % 16;
                            int v = data.Base[a][t][i] * inv;
                            if (a != mc.Fixed)
                            {
                                int slot = a == a0 ? 0 : 1;
                                for (int k = 0; k < point.Length; k++)
                                    v += point[k] * mc.Directions[k][slot][t][i];
                            }
                            x[Width * t + j] = Mod(v, p);
                        }
                }
                else
                {
                    var chart = data.Charts[AffineSamples++ % data.Charts.Length];
                    int[] point = chart.Select(_ => rng.Next(p)).ToArray();
                    x = new int[48 * Width];
                    for (int t = 0; t < 48; t++)
                        for (int j = 0; j < Width; j++)
                        {
                            int a = j / 16, i = j % 16;
                            int v = data.Base[a][t][i] * inv;
                            if (a > 0)
                                for (int k = 0; k < point.Length; k++)
                                    v += point[k] * chart[k][a - 1][t][i];
                            x[Width * t + j] = Mod(v, p);
                        }
                }
                if (bank.Any(y => x.AsSpan().SequenceEqual(y)))
                    continue;
                if (!HasProducts(x))
                    x = x.Chunk(Width).Where(t => HasProducts(t)).SelectMany(t => t).ToArray();
                x = ReduceAffine(x, p);
                Verify(x, p, 1);
                if (x.Length < 48 * Width)
                {
                    Pending.Enqueue(new(p, 1, x));
                    AffineDrops++;
                }
                else
                    bank.Add(x);
            }
            // All starts could drop. Keep a valid input for this dispatch
            // and drain the exact modular hits through the usual queue.
            return bank.Count == 0 ? Fresh(p, 48, count, 0, rng) : [.. bank];
        }
    }
}
