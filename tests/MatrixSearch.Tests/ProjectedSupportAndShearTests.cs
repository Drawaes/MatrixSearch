using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks quotient-projected bilinear support obstructions, elementary basis shears, clean archive slots, and 10-engine migration.</summary>
public sealed class ProjectedSupportAndShearTests
{
    /// <summary>Incompatible two-leg supports emit exact original-coordinate pullback separators, while planted two-leg plus single-leg perturbations pass.</summary>
    [Theory]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(13)]
    public void ProjectedSupportSeparatesIncompatibleSubsetsFromPlantedTwoLegControls(int p)
    {
        int[] exact48 = LoadExactRank48Mod(p);
        Assert.All(FieldResidual(exact48, p), v => Assert.Equal(0, v));

        // Plant two products with full two-leg perturbations (holding axes 0 and 1 fixed)
        // plus twelve disjoint products with single-leg perturbations.
        int[] planted = exact48.ToArray();
        var rng = new Random(20261229 + p);
        (int Prod, int FixedAxis)[] plantedTwoLeg = [(2, 0), (9, 1)];
        foreach (var (prod, fixedAx) in plantedTwoLeg)
        {
            int a1 = (fixedAx + 1) % 3, a2 = (fixedAx + 2) % 3;
            for (int c = 0; c < 16; c++)
            {
                planted[prod * Width + 16 * a1 + c] = (planted[prod * Width + 16 * a1 + c] + rng.Next(1, p)) % p;
                planted[prod * Width + 16 * a2 + c] = (planted[prod * Width + 16 * a2 + c] + rng.Next(1, p)) % p;
            }
        }
        for (int h = 15; h < 27; h++)
        {
            int leg = h % 3;
            for (int k = 0; k < 5; k++)
            {
                int c = rng.Next(16);
                planted[h * Width + 16 * leg + c] = (planted[h * Width + 16 * leg + c] + rng.Next(1, p)) % p;
            }
        }

        int[] plantedRes = FieldResidual(planted, p);
        Assert.Contains(plantedRes, v => v != 0);

        // With no two-leg slots (empty S), the planted quadratic cross-terms are Jacobian-obstructed.
        var emptyProj = LiveState.TestProjectedNonlinearSupport(planted, p, plantedRes, []);
        Assert.False(emptyProj.Compatible);
        Assert.NotEmpty(emptyProj.Separator);
        Assert.True(LiveState.VerifyProjectedSeparatorCertificate(planted, p, plantedRes, [], emptyProj.Separator));

        // With only one of the two planted two-leg slots, the remaining quadratic cross-term still obstructs.
        (int Prod, int FixedAxis)[] halfSlots = [plantedTwoLeg[0]];
        var halfProj = LiveState.TestProjectedNonlinearSupport(planted, p, plantedRes, halfSlots);
        Assert.False(halfProj.Compatible);
        Assert.True(LiveState.VerifyProjectedSeparatorCertificate(planted, p, plantedRes, halfSlots, halfProj.Separator));
        Assert.Equal(0, LiveState.CountUnlockedSeparatorContractions(planted, p, plantedTwoLeg[0].Prod, plantedTwoLeg[0].FixedAxis, halfProj.Separator, []));
        Assert.True(LiveState.CountUnlockedSeparatorContractions(planted, p, plantedTwoLeg[1].Prod, plantedTwoLeg[1].FixedAxis, halfProj.Separator, []) > 0);

        // Including both true (prod, fixedAxis) slots makes the quotient-projected system solvable.
        var fullProj = LiveState.TestProjectedNonlinearSupport(planted, p, plantedRes, plantedTwoLeg);
        Assert.True(fullProj.Compatible);
        Assert.Empty(fullProj.Separator);
    }

    /// <summary>Separator-contraction reselection upgrades incompatible initial supports on four-law lower-rank seeds.</summary>
    [Theory]
    [InlineData(41, 7)]
    [InlineData(42, 11)]
    [InlineData(44, 7)]
    [InlineData(46, 7)]
    public void NonlinearRepairFindsProjectedCompatibleSupportsOnCleanSeeds(int rank, int p)
    {
        int[] clean = LoadCleanFixtureFactors(rank, p);
        int[] res = FieldResidual(clean, p);

        // Single-slot supports on lower-rank clean seeds are projected-incompatible and produce valid certificates.
        (int Prod, int FixedAxis)[] single = [(0, 0)];
        var singleCheck = LiveState.TestProjectedNonlinearSupport(clean, p, res, single);
        Assert.False(singleCheck.Compatible);
        Assert.True(LiveState.VerifyProjectedSeparatorCertificate(clean, p, res, single, singleCheck.Separator));
        Assert.Equal(0, LiveState.CountUnlockedSeparatorContractions(clean, p, 0, 0, singleCheck.Separator, []));

        bool ok = LiveState.TryMultiProductNonlinearRepair(
            clean, p, null, [], new Random(1700 + rank),
            out int[] repaired, out ulong mask, out _, out _,
            out _, out _, out _, out _, out _, out var metrics,
            strictSingleLegHelpers: true, allowPartialCover: false);

        Assert.True(ok);
        Assert.NotEqual(0UL, mask);
        Assert.True(metrics.ProjectedTested);
        Assert.True(metrics.ProjectedCompatible);
        var sub = LiveState.Evaluate216(repaired, p);
        Assert.Equal(0, sub.DeficientBlocks + sub.SpanDeficientBlocks + sub.PairedDeficientBlocks + sub.LocalRankSumDeficientBlocks);
    }

    /// <summary>Exact rank-48 passes all elementary shears, whereas single-frame clean seeds expose hidden shear failures.</summary>
    [Theory]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(13)]
    public void ElementaryShearPanelPreservesRank48AndInvertsCleanly(int p)
    {
        int[] exact48 = LoadExactRank48Mod(p);
        Assert.Equal(0, LiveState.EvaluateShearPanel8(exact48, p, out int firstFail));
        Assert.Equal(-1, firstFail);

        int[] sheared = new int[exact48.Length];
        int[] restored = new int[exact48.Length];
        foreach (var (axis, i, j, sign) in LiveState.ShearPanel8)
        {
            LiveState.ApplyElementaryShear(exact48, sheared, p, axis, i, j, sign);
            Assert.All(FieldResidual(sheared, p), v => Assert.Equal(0, v));

            LiveState.ApplyElementaryShear(sheared, restored, p, axis, i, j, -sign);
            Assert.Equal(exact48, restored);

            int[] composedInv = LiveState.ComposeShearBasisInv48(null, p, axis, i, j, sign);
            int[] unapplied = LiveState.UnapplyBasisFrame(sheared, composedInv, p);
            Assert.Equal(exact48, unapplied);
        }

        if (p == 7)
        {
            int[] clean41 = LoadCleanFixtureFactors(41, 7);
            int shearFailures = LiveState.EvaluateShearPanel8(clean41, 7, out int failIdx);
            Assert.True(shearFailures > 0);
            Assert.InRange(failIdx, 0, LiveState.ShearPanel8.Length - 1);
        }
    }

    /// <summary>CleanStructBest preserves a superior target-hole or exact-block record within 24 coordinates while CleanAlt enforces distance at least 24.</summary>
    [Fact]
    public void CleanStructBestRetainsCloseStructuralWinnerWithoutViolatingCleanAltDistance()
    {
        int[] baseClean = LoadCleanFixtureFactors(46, 7);
        int[] baseRes = FieldResidual(baseClean, 7);
        int baseErr = baseRes.Count(v => v != 0);
        var baseSub = LiveState.Evaluate216(baseClean, 7, null, baseRes);
        Assert.Equal(0, baseSub.DeficientBlocks + baseSub.SpanDeficientBlocks + baseSub.PairedDeficientBlocks + baseSub.LocalRankSumDeficientBlocks);

        // Find a 1-coordinate neighbor that remains four-law clean and feasible with a different (errors, targetHoles, exactBlocks) profile.
        int[]? closeNeighbor = null;
        int[]? neighborRes = null;
        LiveState.SubproblemSummary neighborSub = default;
        int neighborErr = 0;
        int baseHoles = LiveState.CountTargetHoles(baseRes);
        int[] trial = baseClean.ToArray();
        for (int idx = 0; idx < trial.Length && closeNeighbor == null; idx++)
        {
            int orig = trial[idx];
            for (int v = 0; v < 7; v++)
            {
                if (v == orig)
                    continue;
                trial[idx] = v;
                LiveState.Evaluate216FastGate(trial, 7, null, out int dFast, out int sFast);
                if (dFast == 0 && sFast == 0 && LiveState.FullFeasible(trial, 7))
                {
                    int[] r = FieldResidual(trial, 7);
                    int e = r.Count(x => x != 0);
                    var sub = LiveState.Evaluate216(trial, 7, null, r);
                    if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                        sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
                    {
                        int holes = LiveState.CountTargetHoles(r);
                        if ((e > baseErr && (holes < baseHoles || sub.ExactBlocks > baseSub.ExactBlocks)) ||
                            (e < baseErr && (holes > baseHoles || sub.ExactBlocks < baseSub.ExactBlocks)))
                        {
                            closeNeighbor = trial.ToArray();
                            neighborRes = r;
                            neighborSub = sub;
                            neighborErr = e;
                            break;
                        }
                    }
                }
            }
            trial[idx] = orig;
        }

        Assert.NotNull(closeNeighbor);
        var lane = new LiveState.PrimeLane { Rank = 46, P = 7, Origin = "orbit/Split" };
        LiveState.UpdateProtectedCleanArchive(lane, baseClean, baseErr, baseRes, in baseSub, isRefresh: false, out bool rec1);
        LiveState.UpdateProtectedCleanArchive(lane, closeNeighbor!, neighborErr, neighborRes!, in neighborSub, isRefresh: false, out bool rec2);

        Assert.True(rec1);
        Assert.True(rec2);
        Assert.Equal(Math.Min(baseErr, neighborErr), lane.CleanBestErrors);
        Assert.Equal(46 * Width, lane.CleanStructBest.Length);
        Assert.Empty(lane.CleanAlt);
    }

    /// <summary>Clean-guard SAT requests encode the -30000 wire range and legacy 9-engine checkpoints migrate cleanly to 10 engines with clamped credits.</summary>
    [Fact]
    public void CleanGuardWireProtocolAndTenEngineAllocationMigrationWork()
    {
        int[] original = Enumerable.Range(0, 48 * 41).Select(i => i % 7).ToArray();
        byte[] payload = Array.ConvertAll(original, x => (byte)x);
        using var request = new MemoryStream();
        using var reply = new MemoryStream(payload);

        var (values, variants) = LiveSatClient.Exchange(request, reply, original, 7, 12345, 2500, null, blockExplore: false, cleanGuard: true);
        Assert.Same(original, values);
        Assert.Empty(variants);
        request.Position = 0;
        using var reader = new BinaryReader(request);
        Assert.Equal(-34107, reader.ReadInt32());

        const string legacy9Json = """
            {
              "Skip47": true,
              "Targets": [0, 14, 1, 1, 0.5, 1.5, 2, 52, 28],
              "Credit": [0, 343210.5, -19500.0, 120.0, 0, 0, 0, -45000.0, 500.0],
              "Work": [0, 1000, 100, 100, 100, 100, 100, 5000, 2000]
            }
            """;
        var migrated = JsonSerializer.Deserialize<LiveAllocation>(legacy9Json)!;
        Assert.Equal(10, migrated.Targets.Length);
        Assert.Equal(10, migrated.Credit.Length);
        Assert.All(migrated.Credit, c => Assert.InRange(c, -8000.0, 8000.0));
        Assert.Equal(8000.0, migrated.Credit[1]);
        Assert.Equal(-8000.0, migrated.Credit[7]);
        Assert.Equal(100.0, migrated.Targets.Sum(), precision: 6);
        Assert.True(migrated.Targets[9] >= 11.0);
    }

    private static int[] LoadExactRank48Mod(int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
        var terms = doc.RootElement.GetProperty("Terms");
        return Enumerable.Range(0, terms.GetArrayLength()).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p)));
        }).ToArray();

        static int ParseRationalMod(string s, int modulus)
        {
            string[] parts = s.Split('/');
            int num = Mod(int.Parse(parts[0]), modulus);
            if (parts.Length == 1)
                return num;
            int den = Mod(int.Parse(parts[1]), modulus);
            return num * Reciprocal(den, modulus) % modulus;
        }
    }

    private static int[] LoadCleanFixtureFactors(int rank, int p)
    {
        string path = File.Exists("clean_lower40_45.json")
            ? "clean_lower40_45.json"
            : "fixtures/field/clean_lower40_45.json";
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        foreach (var item in doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray())
        {
            if (item.GetProperty("Rank").GetInt32() == rank && item.GetProperty("P").GetInt32() == p)
                return item.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        }
        throw new InvalidDataException($"Missing clean fixture for R{rank} F{p}");
    }
}
