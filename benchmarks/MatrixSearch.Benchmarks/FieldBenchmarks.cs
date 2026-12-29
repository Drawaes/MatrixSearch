using System.Text.Json;
using BenchmarkDotNet.Attributes;
using LiveState = RankGpu.LiveState;

namespace MatrixSearch.Benchmarks;

/// <summary>CPU costs for one solver input over F7. All inputs come from the tracked field fixtures.</summary>
[MemoryDiagnoser]
public class FieldBenchmarks
{
    private const int Modulus = 7;
    private readonly int[] _residual = new int[4096];
    private int[] _factors = null!;
    private int[] _damaged = null!;

    /// <summary>Number of rank-one terms in the input.</summary>
    [Params(40, 46)]
    public int Rank { get; set; }

    /// <summary>Select a real search record and give its first two terms identical paired columns.</summary>
    [GlobalSetup]
    public void Setup()
    {
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json"));
        using var data = JsonDocument.Parse(file);
        var lane = data.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(x => x.GetProperty("Rank").GetInt32() == Rank && x.GetProperty("P").GetInt32() == Modulus);
        _factors = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        _damaged = (int[])_factors.Clone();
        Array.Copy(_damaged, 16, _damaged, 48 + 16, 32);
        RankGpu.FieldResidual(_factors, Modulus, _residual);
    }

    /// <summary>Contract the tensor into a caller-owned destination.</summary>
    [Benchmark]
    public void Residual() => RankGpu.FieldResidual(_factors, Modulus, _residual);

    /// <summary>Check all global span, matrix rank and paired column conditions.</summary>
    [Benchmark]
    public bool Feasibility() => LiveState.FullFeasible(_factors, Modulus);

    /// <summary>Prepare one full set of 16 fibres for GPU mode descent.</summary>
    [Benchmark]
    public int ModePreparation() => LiveState.PrepareModeSystem(_factors, Modulus, 1, 17, 2048).Terms.Length;

    /// <summary>Evaluate all 216 local restrictions with a known residual.</summary>
    [Benchmark]
    public int LocalRestrictions() => LiveState.Evaluate216(_factors, Modulus, residual: _residual).ExactBlocks;

    /// <summary>Absorb a dependent paired column and refill the free slot.</summary>
    [Benchmark]
    public int Refill() => LiveState.AbsorbAndRefill(_damaged, Modulus).Errors;
}
