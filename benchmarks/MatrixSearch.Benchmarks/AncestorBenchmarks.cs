using System.Text.Json;
using BenchmarkDotNet.Attributes;
using LiveState = RankGpu.LiveState;

namespace MatrixSearch.Benchmarks;

/// <summary>Measure the repair-window restriction for a transformed 46-product deletion.</summary>
[MemoryDiagnoser]
public class AncestorBenchmarks
{
    private int[] _factors = null!;
    private int[] _frame = null!;

    /// <summary>Field of the partial ancestor.</summary>
    [Params(7, 11)]
    public int Prime { get; set; }

    /// <summary>Require a real match so a missing fixture cannot produce an empty benchmark.</summary>
    [GlobalSetup]
    public void Setup()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes("fixtures/partial.json"));
        var parent = document.RootElement.EnumerateArray().First(row => row.GetProperty("p").GetInt32() == Prime);
        var terms = parent.GetProperty("terms").Deserialize<int[][][]>()!;
        int[] deleted = terms.Take(46).SelectMany(term => term.SelectMany(leg => leg)).ToArray();
        _frame = LiveState.IdentityFrame48();
        _frame[1] = 2;
        _factors = LiveState.ApplyBasisFrame(deleted, _frame, Prime);
        if (MatchBothFrames() != (Prime == 7 ? 10 : 9))
            throw new InvalidDataException("Unexpected minimum number of changed products.");
    }

    /// <summary>Match the search frame and restore the original frame before testing its products.</summary>
    [Benchmark]
    public int MatchBothFrames() => LiveState.DetectPartialAncestorConstraint(_factors, Prime, _frame).MinCoreDrops;
}
