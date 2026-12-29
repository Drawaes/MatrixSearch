using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class RankGpu
{
    [LibraryImport("matrix_core", EntryPoint = "core_fit_seeded")]
    private static unsafe partial int CoreFit(float* starts, float* target, float* scores, int prime, int count, int sweeps,
        float* ms, float* parents, uint seed, int rotation, int warm, int guided);

    private static unsafe double CoreKernel(float[] starts, float[] target, float[] scores, int prime, int sweeps,
        uint seed = 0, float[]? parents = null, int rotation = 0, bool warm = false, bool guided = false, bool guard = false)
    {
        if (target.Length != 512 || starts.Length != scores.Length * 24 * (prime == 0 ? 7 : 15) ||
            seed != 0 && prime != 0 && parents?.Length != 2904)
            throw new ArgumentException("Core buffer mismatch");
        float ms;
        fixed (float* a = starts, b = target, c = scores, d = parents)
        {
            int rc = CoreFit(a, b, c, prime, scores.Length, sweeps, &ms, d, seed, rotation, warm ? 1 : 0, (guided ? 1 : 0) | (guard ? 2 : 0));
            if (rc != 0)
                throw new InvalidOperationException($"CUDA core solver failed ({rc})");
        }
        return ms;
    }

    private sealed record CoreMap(int Denominator, int[][] Numerators);
    private sealed record CoreProblem(int TensorDenominator, int FactorDenominator, int[][][] TensorNumerators,
        int[][][] Fixed32Numerators, int[][][] Control16Numerators, CoreMap[] LiftUVW);
    private sealed class CoreData
    {
        internal readonly int[] Fixed, Control, Full, Target;
        internal readonly CoreMap[] Maps;
        internal readonly double[][][] Basis;
        internal readonly float[] Tensor;
        internal readonly int[][] Directions;
        internal readonly int[][] Anchors;
        internal readonly int[] Ranks;
        internal CoreData()
        {
            using var stream = SolverTables.Embedded("RankCore.json");
            Pencils.CheckFixedCore(stream);
            stream.Position = 0;
            var model = JsonSerializer.Deserialize<CoreProblem>(stream, new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
            static int[] Flatten(int[][][] t) => t.SelectMany(a => a.SelectMany(b => b)).ToArray();
            Fixed = Flatten(model.Fixed32Numerators);
            Control = Flatten(model.Control16Numerators);
            Maps = model.LiftUVW;
            Target = Flatten(model.TensorNumerators);
            Tensor = Array.ConvertAll(Target, x => x / 64f);
            if (model.TensorDenominator != 64 || model.FactorDenominator != 4 || Fixed.Length != 32 * Width ||
                Control.Length != 16 * 24 || Target.Length != 512 || Maps.Length != 3 ||
                Maps.Any(m => m.Denominator is not (1 or 4) || m.Numerators.Length != 16 || m.Numerators.Any(v => v.Length != 8)))
                throw new InvalidDataException("Unexpected core fixture");
            Basis = Maps.Select(map => Enumerable.Range(0, 8).Select(i => map.Numerators.Select(row =>
                (double)row[i] / map.Denominator).ToArray()).ToArray()).ToArray();
            var full = new List<int>(Fixed);
            for (int t = 0; t < 16; t++)
                for (int a = 0; a < 3; a++)
                    foreach (var row in Maps[a].Numerators)
                    {
                        int n = 0;
                        for (int j = 0; j < 8; j++)
                            n += row[j] * Control[24 * t + 8 * a + j];
                        if (n % Maps[a].Denominator != 0)
                            throw new InvalidDataException("Non-grid control");
                        full.Add(n / Maps[a].Denominator);
                    }
            Full = full.ToArray();
            for (int n = 0; n < 512; n++)
            {
                int value = 0;
                for (int t = 0; t < Control.Length; t += 24)
                    value += Control[t + n / 64] * Control[t + 8 + n / 8 % 8] * Control[t + 16 + n % 8];
                if (value != Target[n])
                    throw new InvalidDataException("Damaged reduced tensor");
            }
            if (VerifiedGrid(Full, 4) == null)
                throw new InvalidDataException("Invalid rank-48 embedding");
            List<int[]> dirs = [];
            List<int> ranks = [];
            for (int code = 1; code < 6561; code++)
            {
                int[] v = new int[8];
                for (int i = 0, x = code; i < 8; i++, x /= 3)
                    v[i] = x % 3 == 2 ? -1 : x % 3;
                if (v.First(x => x != 0) < 0)
                    continue;
                int[] m = new int[64];
                for (int i = 0; i < 8; i++)
                    for (int j = 0; j < 64; j++)
                        m[j] += v[i] * Target[64 * i + j];
                ranks.Add(CoreRank3(m));
                dirs.Add(v);
            }
            Directions = dirs.ToArray();
            Ranks = ranks.ToArray();
            Anchors = Directions.Where((_, i) => Ranks[i] == 8).ToArray();
            if (Anchors.Length != 1378 || Directions.Length != 3280)
                throw new InvalidDataException("Invalid slice ranks");
        }
    }

    private static readonly Lazy<CoreData> CoreFixture = new(() => new CoreData());
    private static int CoreRank3(int[] a)
    {
        int row = 0;
        for (int j = 0; j < 8; j++)
        {
            int i = row;
            while (i < 8 && a[8 * i + j] % 3 == 0)
                i++;
            if (i == 8)
                continue;
            int p = Mod(a[8 * i + j], 3);
            for (int k = j; k < 8; k++)
                (a[8 * row + k], a[8 * i + k]) = (a[8 * i + k], a[8 * row + k]);
            for (int b = row + 1; b < 8; b++)
            {
                int c = Mod(a[8 * b + j] * p, 3);
                for (int k = j; k < 8; k++)
                    a[8 * b + k] = Mod(a[8 * b + k] - c * a[8 * row + k], 3);
            }
            row++;
        }
        return row;
    }

    // A compressed search always expands through its own basis and frozen
    // complement. Only the complete tensor goes to the independent verifier.
    private sealed record CoreChart(int[] Fixed, double[][][] Basis, float[] Target, float[] Control, ulong Mask, int Divisor = 4);
    private const ulong OriginalCore = 0xffffUL << 32;
    private static CoreChart MainChart()
    {
        var d = CoreFixture.Value;
        var factors = new float[16 * Width];
        for (int i = 0; i < d.Control.Length; i++)
            factors[i / 8 * 16 + i % 8] = d.Control[i] / 4f;
        return new(d.Fixed, d.Basis, d.Tensor, factors, OriginalCore);
    }

    // The coordinate extraction in the fixture is exact but non-isometric.
    // Orthonormal fibers make local squared loss equal full tensor loss.
    private static readonly Lazy<CoreChart> OrthoCore = new(() =>
    {
        var d = CoreFixture.Value;
        var residual = GridResidual(d.Fixed, 4);
        var q = Enumerable.Range(0, 3).Select(a => FiberBasis(residual, a)).ToArray();
        if (q.Any(b => b.Length != 8))
            throw new InvalidDataException("Unexpected residual dimension");
        var parent = LocalStarts(d.Full, 4, CoreSlots(OriginalCore), q, 1, new Random(1));
        return new(d.Fixed, q, CompressTarget(residual, 4, q), parent, OriginalCore);
    });

    private static void ProjectSlices(float[] starts, CoreChart chart)
    {
        var basis = CoreFixture.Value.Basis;
        Span<double> change = stackalloc double[64];
        Span<float> copy = stackalloc float[8];
        for (int a = 0; a < 3; a++)
        {
            for (int j = 0; j < 8; j++)
                for (int k = 0; k < 8; k++)
                    change[8 * j + k] = Inner(chart.Basis[a][j], basis[a][k]);
            for (int t = 0; t < starts.Length; t += Width)
            {
                var leg = starts.AsSpan(t + 16 * a, 8);
                leg.CopyTo(copy);
                for (int j = 0; j < 8; j++)
                {
                    double value = 0;
                    for (int k = 0; k < 8; k++)
                        value += change[8 * j + k] * copy[k];
                    leg[j] = (float)value;
                }
            }
        }
    }

    private static double[] ExpandCore(CoreChart chart, ReadOnlySpan<float> factors)
    {
        int offset = chart.Fixed.Length;
        double[] full = new double[offset + factors.Length];
        for (int i = 0; i < offset; i++)
            full[i] = chart.Fixed[i] / (double)chart.Divisor;
        for (int t = 0; t < factors.Length; t += Width)
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < chart.Basis[a].Length; i++)
                    for (int j = 0; j < 16; j++)
                        full[offset + t + 16 * a + j] += chart.Basis[a][i][j] * factors[t + 16 * a + i];
        return full;
    }

    private static int[] ModularCore(int[] local, int p)
    {
        var d = CoreFixture.Value;
        var result = new int[d.Fixed.Length + local.Length * 2];
        int inv = Reciprocal(4 % p, p);
        for (int i = 0; i < d.Fixed.Length; i++)
            result[i] = Mod(d.Fixed[i] * inv, p);
        int n = d.Fixed.Length;
        for (int t = 0; t < local.Length; t += 24)
            for (int a = 0; a < 3; a++)
                foreach (var row in d.Maps[a].Numerators)
                {
                    int v = 0;
                    for (int i = 0; i < 8; i++)
                        v += local[t + 8 * a + i] * row[i];
                    result[n++] = Mod(v * Reciprocal(d.Maps[a].Denominator % p, p), p);
                }
        return result;
    }
}
