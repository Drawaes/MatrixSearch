using System.Text.Json;
using BenchmarkDotNet.Attributes;

namespace MatrixSearch.Benchmarks;

/// <summary>Projection, refinement and rational recovery from the same rank-46 input.</summary>
[MemoryDiagnoser]
public class QrBenchmarks
{
    private const double Ridge = 1e-10;
    private readonly double[] _real = new double[46 * 48];
    private readonly double[] _imaginary = new double[46 * 48];

    /// <summary>Drop two terms of the embedded rank-48 formula and perturb the remaining legs.</summary>
    [GlobalSetup]
    public void Setup()
    {
        using var stream = SolverTables.Embedded("RankOrbitSeeds.json");
        using var document = JsonDocument.Parse(stream);
        var coefficients = document.RootElement.GetProperty("Sixteenths");
        var rng = new Random(46);
        for (int i = 0; i < _real.Length; i++)
        {
            _real[i] = coefficients[i].GetInt32() / 16.0 + (rng.NextDouble() - 0.5) * 0.01;
            _imaginary[i] = (rng.NextDouble() - 0.5) * 0.015;
        }
    }

    /// <summary>Fit the third leg once and verify the residual by direct contraction.</summary>
    [Benchmark]
    public double RealProjection() => LiveQR.Refine(_real, null, steps: 0, Ridge).Relative;

    /// <summary>Start a fresh complex trajectory on each call, with a four-step budget.</summary>
    [Benchmark]
    public double ComplexRefinement() => LiveQR.Refine(_real, _imaginary, steps: 4, Ridge).Relative;

    /// <summary>Attempt bounded rational recovery of the perturbed real input.</summary>
    [Benchmark]
    public int[]? RationalRecovery() => LiveGauge.Recover(_real);
}
