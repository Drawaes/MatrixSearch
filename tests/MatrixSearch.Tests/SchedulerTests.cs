using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks candidate selection and serialized scheduler diagnostics without launching any engines.</summary>
public sealed class SchedulerTests
{
    /// <summary>Retain the first representative of each factor fingerprint and count population slots before deduplication.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void ParentOrderAndPopulationQuotaSurviveDuplicateCaps(int slot)
    {
        using var state = new LiveState();
        int rank = 47 - slot;
        int otherSlot = 1 - slot;
        Candidate alternate = Donor(47, 1);
        Candidate leader = Donor(rank, 2);
        Candidate copy = leader with { Round = 99, Factors = leader.Factors.ToArray() };
        state.Alternate[0] = alternate;
        Array.Fill(state.Leaders, leader, slot * LiveState.Caps.Length, LiveState.Caps.Length);
        state.Leaders[otherSlot * LiveState.Caps.Length] = Donor(47 - otherSlot, 10);
        state.Portfolios[slot].Champions[0] = Donor(rank, 3);
        state.Recent[slot] = [copy, Donor(rank, 4)];
        state.ExploreParents[slot] = Donor(rank, 5);
        state.Released[slot] = Donor(rank, 6);

        // The over-cap donor consumes no quota. The duplicate consumes one,
        // leaving three slots before the last population member.
        Candidate[] population = [Donor(rank, 40000), Donor(rank, 7), copy, Donor(rank, 8), Donor(rank, 9), Donor(rank, 11)];
        var parents = state.Parents(slot, population);
        Assert.Equal(Enumerable.Range(1 + slot, 9 - slot), parents.Select(c => c.Round));
        Assert.Same(leader, parents[1 - slot]);
    }

    private static Candidate Donor(int rank, int id)
    {
        double[] factors = new double[rank * Width];
        factors[0] = factors[16] = 1;
        factors[32] = id;
        return new Candidate(rank, id, 0, 0, 0, "test", 1, factors);
    }

    /// <summary>Each engine has two timing slots. A lane's two records can agree and then diverge.</summary>
    [Fact]
    public void SchedulerReportsPairedEngineTimesAndIndependentLaneRanks()
    {
        using var state = new LiveState();
        state.Device[0] = 1;
        state.Device[14] = 2;
        state.Device[15] = 5;
        state.Batches[14] = 3;
        state.Batches[15] = 4;
        var lane = new LiveState.PrimeLane { Rank = 46, P = 7, Best = new int[46 * Width] };
        lane.Best[0] = 1;
        lane.FeasibleBest = lane.Best.ToArray();
        state.PrimeLanes.Add(lane);

        JsonElement Summary() => JsonSerializer.SerializeToElement(state.Summary()).GetProperty("scheduler");
        var summary = Summary();
        var prime = summary.GetProperty("engines")[7];
        Assert.Equal("prime", prime.GetProperty("name").GetString());
        Assert.Equal(7, prime.GetProperty("kernelMs").GetDouble());
        Assert.Equal(87.5, prime.GetProperty("actualPercent").GetDouble());
        Assert.Equal([3, 4], prime.GetProperty("batches").Deserialize<int[]>()!);
        var record = summary.GetProperty("primeLanes")[0];
        Assert.Equal([1, 0, 0], record.GetProperty("rankSums").Deserialize<int[]>()!);
        Assert.Equal([1, 0, 0], record.GetProperty("feasibleRankSums").Deserialize<int[]>()!);

        lane.FeasibleBest[5] = 1;
        var next = Summary().GetProperty("primeLanes")[0];
        Assert.Equal([1, 0, 0], next.GetProperty("rankSums").Deserialize<int[]>()!);
        Assert.Equal([2, 0, 0], next.GetProperty("feasibleRankSums").Deserialize<int[]>()!);
    }
}
