using System.Numerics;
using System.Text.Json;

internal static partial class RankGpu
{
    private static void TestRepairRoute()
    {
        var point = RepairSource.Value;
        int[] Block(int set) => LocalTensor(point.Values, new int[4096],
            RepairBlock.Where((_, i) => (set & (1 << i)) != 0).ToArray());
        var h = new Progress { Representatives = [point], Audits = [SealAudit(new(AuditId(point), 12, 36543508846, true, [25585120399368]))] };
        RecheckTwelve(h);
        RecheckTwelve(h);
        if (h.Audits.Single() is not { Stopped: false, Offset: 36543508847 } || h.Rechecked.Length != 1)
            throw new InvalidOperationException("Audit cursor replay failed");
        var rng = new Random(419);
        int[] planted = Enumerable.Range(0, 12 * 48).Select(i => i % 16 < 8 ? rng.Next(-6, 7) : 0).ToArray();
        if (!AuditPossible(LocalTensor(planted, new int[4096], Enumerable.Range(0, 12).ToArray()), 12))
            throw new InvalidOperationException("Excluded planted equality");
        int[] difficult = [8191, 12287, 20479, 36863, 62431, 62461, 63453, 64477, 64951, 64958, 65014, 65135, 65147, 65259, 65387, 65462];
        if (difficult.Any(set => !EqualityExclusion(Block(set))))
            throw new InvalidOperationException("Weak equality test");
        var open = Enumerable.Range(0, 65536).Where(m => BitOperations.PopCount((uint)m) == 14 && CompletionBound(Block(m), 13, 8) <= 13);
        if (!open.SequenceEqual(OpenMasks))
            throw new InvalidOperationException("Repair mask census mismatch");
        foreach (var chart in RepairCharts.Value)
        {
            if (Loss(ExpandCore(chart, chart.Control)) > 1e-7)
                throw new InvalidOperationException("Bad repair expansion");
            // Omit one product from the target too. The planted decomposition
            // must survive the same CUDA kernel used for compression.
            var q = chart.Basis;
            var slots = CoreSlots(chart.Mask);
            var terms = LocalStarts(point.Values, 16, slots[..13], q, 1, rng);
            var target = CompressTarget(LocalTensor(point.Values, new int[4096], slots[..13]), 16, q);
            float[] cost = new float[1];
            RunLocal(terms, target, cost, 13, q[0].Length, q[1].Length, q[2].Length, 2);
            if (!(cost[0] < .001))
                throw new InvalidOperationException($"Planted 13-product fit failed {cost[0]}");
        }
        var old = new CorePlan();
        h.Core = UpgradeCore(old with { Arms = old.Arms[..10], Credit = new double[10], Baseline = new double[10] });
        var restored = JsonSerializer.Deserialize<CorePlan>(JsonSerializer.Serialize(h.Core))!;
        ValidateCore(restored);
        var legacy = UpgradeCore(old with
        {
            Targets = old.Targets.Select(t => t with { Visits = 1 }).ToArray(),
            Arms = old.Arms.Select(a => a.Name == "target14" ? a with { Visits = 24, Starts = 1536, TargetMs = 123 } : a).ToArray()
        });
        if (legacy.Arms[10].Starts != 1536 || CoreShares(legacy)[10] != 0 || NextCore(legacy) == 10 ||
            CoreCertificates.Checked.Value.Length != 24)
            throw new InvalidOperationException("Target retirement failed");
        Console.WriteLine("Audit replay, 120 masks, 24 incidence exclusions, exact maps and planted CUDA controls passed.");
    }
}
