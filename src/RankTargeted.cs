using System.Text.Json;

internal static partial class RankGpu
{
    // Zero-based local masks refer to this ordered block. The tensor of the
    // other 34 terms includes the simple residual of the 47-term grid point.
    private static readonly int[] RepairBlock = [3, 12, 14, 16, 17, 32, 34, 38, 40, 41, 42, 44, 35, 36, 39, 45];
    private static readonly int[] OpenMasks = [16383, 24575, 28671, 40959, 45055, 53247, 62463, 63455, 63485, 64479, 64509, 64959, 65015, 65022, 65151, 65263, 65275, 65391, 65403, 65463, 65470, 65501, 65515, 65526];
    private static readonly Lazy<RepairPoint> RepairSource = new(() =>
    {
        using var file = SolverTables.Embedded("RankRepairCore.json");
        using var json = JsonDocument.Parse(file);
        var source = json.RootElement;
        var point = new RepairPoint(16, source.GetProperty("Values").Deserialize<int[]>()!, default, 0, 73518);
        if (AuditId(point) != "16-1C15DB8E88013F9C491FAE54F1BF3E6EBEA1275BE346E686FC4F37997EB0EAD6")
            throw new InvalidDataException("Damaged rank-47 repair seed");
        return point;
    });

    private static CoreChart MakeRepair(int mask)
    {
        var point = RepairSource.Value;
        int[] error = new int[Width];
        error[4] = 8;
        error[5] = 16;
        error[6] = -16;
        error[16 + 6] = error[32 + 9] = 16;
        int[] selected = RepairBlock.Where((_, i) => (mask & (1 << i)) != 0).ToArray();
        var frozen = Enumerable.Range(0, 47).Except(selected)
            .SelectMany(i => point.Values[(i * Width)..((i + 1) * Width)]).Concat(error).ToArray();
        int[] local = LocalTensor(point.Values, new int[4096], selected);
        if (selected.Length != 14 || !GridResidual(frozen, 16).SequenceEqual(local))
            throw new InvalidDataException("Incorrect frozen repair complement");
        var q = Enumerable.Range(0, 3).Select(a => FiberBasis(local, a)).ToArray();
        return new(frozen, q, CompressTarget(local, 16, q), LocalStarts(point.Values, 16, selected, q, 1, new Random(0)),
            selected.Aggregate(0UL, (v, t) => v | (1UL << t)), 16);
    }
    private static readonly Lazy<CoreChart[]> RepairCharts = new(() => OpenMasks.Select(MakeRepair).ToArray());
    internal sealed record TargetFit(long Visits = 0, double? Loss = null, float[]? Parent = null);
}
