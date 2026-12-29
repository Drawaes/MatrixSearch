using BenchmarkDotNet.Attributes;
using ModularOrbit = RankGpu.LiveModularOrbit;

namespace MatrixSearch.Benchmarks;

/// <summary>CPU preparation and packing of individual field systems from a signed batch.</summary>
[MemoryDiagnoser]
public class JointBenchmarks
{
    private const int Modulus = 7;
    private const int Seed = 113;
    private const int Trials = 4096;
    private readonly RankGpu.TiedColumnWorkspace _workspace = new();
    private ModularOrbit.TiedPlan _plan = null!;
    private int[] _tied = null!;
    private int[] _signed = null!;
    private int[][] _images = null!;
    private int[] _starts = null!;
    private int[] _axes = null!;
    private int[] _packed = null!;

    /// <summary>Draw fixed orbit inputs and size the reusable buffers outside the measured calls.</summary>
    [GlobalSetup]
    public void Setup()
    {
        _plan = new ModularOrbit.TiedPlan("SkewS3", Modulus, 42);
        _tied = _plan.Draw(new Random(Seed));

        var rng = new Random(Seed);
        _signed = RankGpu.LiveState.SignedStart("H2", Modulus, rng);
        _images = ModularOrbit.SignedColumns("H2", Modulus);
        int stride = _images[0].Length;
        _starts = Enumerable.Range(0, _signed.Length / stride).Select(i => i * stride).ToArray();
        _axes = _starts.Select(_ => rng.Next(3)).ToArray();

        int tiedTerms = PrepareTied().PackedTerms.Length;
        int signedTerms = PrepareSigned().PackedTerms.Length;
        if (tiedTerms == 0 || signedTerms == 0)
            throw new InvalidDataException("Empty orbit system.");
        _packed = new int[Math.Max(tiedTerms, signedTerms)];
    }

    /// <summary>Expand tied variables across rank-42 products with permuted legs.</summary>
    [Benchmark]
    public int TiedColumns() => Pack(PrepareTied());

    /// <summary>Expand signed variables across rank-46 product pairs.</summary>
    [Benchmark]
    public int SignedColumns() => Pack(PrepareSigned());

    private RankGpu.JointPrepared PrepareTied() => _plan.Prepare(_tied, Seed, Trials, _workspace);

    private RankGpu.JointPrepared PrepareSigned() =>
        RankGpu.PrepareJoint(_signed, Modulus, _starts, _axes, _images, Seed, Trials, workspace: _workspace);

    private int Pack(RankGpu.JointPrepared system)
    {
        var terms = system.PackedTerms;
        terms.CopyTo(_packed);
        return terms.Length;
    }
}
