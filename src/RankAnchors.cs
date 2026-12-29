internal static partial class RankGpu
{
    internal sealed record Position(ulong Id, long[] Next);
    internal sealed partial class Progress
    {
        public ulong[] SpecificIds { get; set; } = [];
        public Position[] Positions { get; set; } = [];
        public SearchBase[] Coordinates { get; set; } = [];
        public RepairPoint? PriorityPoint { get; set; }
        public long PriorityVisits { get; set; }
        public long CursorRestores { get; set; }
        public long TieUpgrades { get; set; }
        public bool AnchorsImported { get; set; }
    }
    private static ulong CoordinateId(RepairPoint p)
    {
        ulong key = 14695981039346656037UL;
        foreach (int v in p.Values)
            key = unchecked((key ^ (uint)v) * 1099511628211UL);
        return key ^ (uint)p.D;
    }
    private static double SquaredLoss(RepairPoint p) => p.Cost.Squared / Math.Pow(p.D, 6);
    private static int Wrong(RepairPoint p) => p.Cost.RequiredMisses + p.Cost.Extra;
    private static int Sparsity(RepairPoint p) => p.Values.Count(x => x != 0);
    private static double Simplicity(RepairPoint p) => p.Values.Sum(x => Math.Abs((double)x)) / p.D;
    private static IOrderedEnumerable<SearchBase> OrderBases(IEnumerable<SearchBase> a) =>
        a.OrderBy(b => b.Score).ThenBy(b => b.Point.Energy).ThenBy(b => SquaredLoss(b.Point))
         .ThenBy(b => Sparsity(b.Point)).ThenBy(b => Simplicity(b.Point));

    private static void CoordinateArchive(Progress h, SearchBase entry)
    {
        var all = h.Coordinates.Append(entry).Concat(h.Bases).DistinctBy(b => CoordinateId(b.Point)).ToArray();
        if (all.Any(b => b.Key == entry.Key && CoordinateId(b.Point) != CoordinateId(entry.Point)))
            h.SpecificIds = h.SpecificIds.Append(CoordinateId(entry.Point)).Distinct().TakeLast(128).ToArray();
        var winners = new[]{all.MinBy(b=>b.Point.Energy)!,all.MinBy(b=>Wrong(b.Point))!,
             all.MinBy(b=>SquaredLoss(b.Point))!,all.MinBy(b=>Sparsity(b.Point))!,all.MinBy(b=>Simplicity(b.Point))!};
        h.Coordinates = winners.Concat(all.OrderBy(b => b.Point.Energy))
            .DistinctBy(b => CoordinateId(b.Point)).GroupBy(b => b.Key).SelectMany(g => g.Take(2)).Take(10).ToArray();
    }

    private static void ImportAnchors(Progress h)
    {
        if (h.AnchorsImported || h.RepairPool.Length == 0)
            return;
        h.AnchorsImported = true;
        foreach (var p in h.RepairPool)
            OfferBase(h, p, GridResidual(p.Values, p.D), true);
        h.Bases = OrderBases(h.Bases).ToArray();
        h.PriorityPoint = h.RepairPool[0];
    }

    private static RepairPoint SelectAnchor(Progress h, int route, Random rng)
    {
        if (h.PriorityPoint is { } urgent && route > 0)
        {
            h.PriorityVisits++;
            h.PriorityPoint = null;
            return urgent;
        }
        if (route == 0)
        {
            long visit = h.Routes[0].Visits;
            return visit % 4 == 3 && h.Bases.Length > 1 ? h.Bases[1 + (int)(visit / 4 % (h.Bases.Length - 1))].Point : h.Bases[0].Point;
        }
        if (h.GuidedVisits % 8 == 4 && h.Frontier.Length > 0)
        {
            foreach (var entry in h.Frontier)
                ApplyAudit(h, entry);
            int releases = h.Frontier.Min(x => Profile(x).Minimum);
            return DiverseParent(h, h.Frontier.Where(x => Profile(x).Minimum == releases).ToArray());
        }
        if (h.GuidedVisits % 4 == 0)
            return h.Bases[0].Point;
        if (h.GuidedVisits % 8 == 2 && ObjectiveParent(h, rng) is { } alternative)
            return alternative;
        if (h.Coordinates.Length > 0 && h.GuidedVisits % 4 == 1)
            return h.Coordinates[rng.Next(h.Coordinates.Length)].Point;
        int index = rng.Next(h.Bases.Length), rival = rng.Next(h.Bases.Length);
        RepairPoint a = h.Bases[index].Point, b = h.Bases[rival].Point;
        if (PoolFor(b).Cover < PoolFor(a).Cover || PoolFor(b).Cover == PoolFor(a).Cover && b.Energy < a.Energy)
        {
            h.CompatibilityWins++;
            return b;
        }
        return a;
    }

    private static void SwitchCursor(Progress h, RepairPoint p)
    {
        ulong id = CoordinateId(p);
        if (h.GroupBaseRound >= 0 && h.GroupBaseKey == id)
            return;
        var saved = h.Positions.FirstOrDefault(x => x.Id == id);
        if (h.GroupBaseRound >= 0)
        {
            var old = new Position(h.GroupBaseKey, h.GroupLanes.Select(l => l.Cursor).ToArray());
            h.Positions = h.Positions.Where(x => x.Id != id && x.Id != old.Id).Append(old).TakeLast(128).ToArray();
            h.BaseChanges++;
        }
        if (saved != null)
            h.CursorRestores++;
        h.GroupBaseKey = id;
        h.GroupBaseRound = p.Round;
        h.GroupLanes = h.GroupLanes.Select((l, i) => l with { Cursor = saved?.Next.ElementAtOrDefault(i) ?? 0 }).ToArray();
    }
}
