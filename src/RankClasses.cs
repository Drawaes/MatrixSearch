using System.Numerics;

internal static partial class RankGpu
{
    // The verified union of prefixes and its complement are recorded in
    // results/rank47-equivalence-93012. IDs include the denominator.
    private static readonly HashSet<string> NineExcluded =
    [
        "16-1C15DB8E88013F9C491FAE54F1BF3E6EBEA1275BE346E686FC4F37997EB0EAD6",
        "16-4E609FC9FB0822B5BA1CEE405C512143A6BB693E446452AE6130E9D8BEEA01F9",
        "16-545F4BBA7E1019C0CD3C82FCF29C9CC83EBDE33E40DDFCD845AEA1D44C451615",
        "16-B2D748AA557FBABA00A38BB8AC93825E7C0771EB96E66759F0C16E216E25E32F",
        "16-6EE38ACE2EEDA43E8A5380BEAAC8C943E06CBE01DEB385B11FC1A0D0D0BDA6AD",
        "8-8E7F51137C6933105A1BD430BA2F702EEBEE05DD982CD91E2C98767908EC8F62",
    ];
    internal sealed record Association(RepairPoint Root, int[] Terms);
    internal sealed partial class Progress
    {
        public RepairPoint[] Representatives { get; set; } = [];
        public long SharedMaps { get; set; }
        public long SymmetrySkips { get; set; }
        public long PrefixSkips { get; set; }
        public long SharedSupports { get; set; }
        public long TenChecks { get; set; }
        public long ImportedTen { get; set; }
        public long TenFits { get; set; }
        public long ElevenChecks { get; set; }
        public long ElevenSymmetry { get; set; }
        public long ElevenPrefixes { get; set; }
        public long ElevenFits { get; set; }
        public long TwelveChecks { get; set; }
        public long TwelveSymmetry { get; set; }
        public long TwelvePrefixes { get; set; }
        public long TwelveFits { get; set; }
        public string[] MappedIds { get; set; } = [];
        // Recompute maps after resume, never trust an unchecked permutation.
        internal readonly Dictionary<string, Association> Classes = [];
        internal readonly Dictionary<string, int[]> Symmetries = [];
    }

    private static ulong TranslateMask(ulong mask, int[] map)
    {
        ulong result = 0;
        while (mask != 0)
        {
            result |= 1UL << map[BitOperations.TrailingZeroCount(mask)];
            mask &= mask - 1;
        }
        return result;
    }

    private static RepairPoint Representative(Progress h, RepairPoint p) =>
        h.Classes.TryGetValue(AuditId(p), out var match) ? match.Root : p;

    private static void RefreshClasses(Progress h)
    {
        foreach (var p in h.Representatives.Concat(h.Frontier).Concat(h.Bases.Take(2).Select(x => x.Point))
                     .Concat(h.Fewest.Take(1)).DistinctBy(AuditId).OrderByDescending(p => NineExcluded.Contains(AuditId(p))))
        {
            var id = AuditId(p);
            if (h.Classes.ContainsKey(id) || Profile(p).Bound != 1)
                continue;
            if (MissingDirections(GridResidual(p.Values, p.D)) == null)
                continue;
            foreach (var root in h.Representatives)
            {
                if (AuditId(root) == id)
                    break;
                var mapping = Projective.Find(root, p);
                if (mapping == null)
                    continue;
                h.Classes[id] = new(root, mapping.Terms);
                if (!h.MappedIds.Contains(id))
                {
                    h.SharedMaps++;
                    h.MappedIds = [.. h.MappedIds.TakeLast(511), id];
                }
                break;
            }
            if (h.Classes.ContainsKey(id))
                continue;
            if (!h.Representatives.Any(x => AuditId(x) == id) && h.Representatives.Length < 12)
                h.Representatives = [.. h.Representatives, p];
            h.Classes[id] = new(p, Enumerable.Range(0, 47).ToArray());
            if (Projective.Find(p, p, true) is { } symmetry)
                h.Symmetries[id] = symmetry.Terms;
        }
        // Raise the starting size without forgetting useful dependent supports.
        foreach (var root in h.Representatives)
        {
            string id = AuditId(root);
            int min = NineExcluded.Contains(id) ? 10 : 1;
            var row = h.Audits.FirstOrDefault(a => a.Id == id);
            foreach (var other in h.Classes.Where(x => AuditId(x.Value.Root) == id))
            {
                if (NineExcluded.Contains(other.Key))
                    min = Math.Max(10, min);
                var prior = h.Audits.FirstOrDefault(a => a.Id == other.Key);
                if (prior != null)
                    min = Math.Max(min, prior.Size);
            }
            if (min <= 1 || row != null && row.Size >= min)
                continue;
            var updated = SealAudit(new(id, min, 0, min > AuditLimit, row?.Supports ?? []));
            h.Audits = [.. h.Audits.Where(a => a.Id != id).TakeLast(159), updated];
        }
        foreach (var p in h.Frontier)
            ApplyAudit(h, p);
    }

    private static ReleaseAudit? SharedEntry(Progress h, RepairPoint p)
    {
        string id = AuditId(p);
        var root = Representative(h, p);
        var entry = h.Audits.FirstOrDefault(a => a.Id == AuditId(root));
        if (entry == null || AuditId(root) == id)
            return entry;
        int[] map = h.Classes[id].Terms;
        return entry with { Supports = entry.Supports.Select(x => TranslateMask(x, map)).ToArray() };
    }

    // The first untested k-set is a lexicographic boundary, not a count
    // that can be added to another permutation's cursor.
    private sealed record PriorPrefix(int[] Terms, ulong Boundary);
    private static PriorPrefix[] OtherPrefixes(Progress h, ReleaseAudit state, int rank)
    {
        if (rank != 47)
            return [];
        List<PriorPrefix> list = [];
        foreach (var a in h.Audits.Where(a => a.Size == state.Size && a.Offset > 0 && a.Id != state.Id))
            if (h.Classes.TryGetValue(a.Id, out var link) && AuditId(link.Root) == state.Id)
                list.Add(new(link.Terms, ReleasedMask(GroupRange(rank, a.Size, a.Offset, 1))));
        return list.ToArray();
    }
    private static bool Earlier(ulong left, ulong right)
    {
        ulong diff = left ^ right;
        return diff != 0 && (left & (1UL << BitOperations.TrailingZeroCount(diff))) != 0;
    }
}
