using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

internal static partial class RankGpu
{
    // Exhaustive exclusions for sizes 1..7 from results/rank47-audit-82735/audit.json.
    private static readonly HashSet<string> SevenExcluded =
    [
        "16-1C15DB8E88013F9C491FAE54F1BF3E6EBEA1275BE346E686FC4F37997EB0EAD6",
        "16-4E609FC9FB0822B5BA1CEE405C512143A6BB693E446452AE6130E9D8BEEA01F9",
        "16-CA59B72C40B1CFA6FAD5928F1B546434ED8A00FF3EBC5D08446D317350128525",
        "8-8E7F51137C6933105A1BD430BA2F702EEBEE05DD982CD91E2C98767908EC8F62",
        "8-E7ACB4B293F227D2B4203ACDF40894C267D1063F34C9A267AF4A875329B9320D",
        "16-D3E82EC770EE829DF45982B106A2E4F19747B528D7A05800FFA3A77D8F91BAA3",
        "16-B2D748AA557FBABA00A38BB8AC93825E7C0771EB96E66759F0C16E216E25E32F",
    ];

    private const int AuditLimit = 12;
    internal sealed record ReleaseAudit(string Id, int Size, long Offset, bool Stopped, ulong[] Supports, string Seal = "");
    internal sealed partial class Progress
    {
        public ReleaseAudit[] Audits { get; set; } = [];
        public AuditProof[] Rechecked { get; set; } = [];
        public long AuditSubsets { get; set; }
        public long AuditDependent { get; set; }
        public long AuditLevels { get; set; }
        public long AuditSurvivors { get; set; }
        public long SupportSeeds { get; set; }
        public long AuditRestarts { get; set; }
        public long ImportedSubsets { get; set; }
        public string[] ReadyAudits { get; set; } = [];
        public long AuditTrials { get; set; }
    }

    private static string AuditId(RepairPoint p) => Profile(p).Id ??= p.D + "-" +
        Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(p.Values.AsSpan())));

    private static ReleaseAudit SealAudit(ReleaseAudit a)
    {
        var text = FormattableString.Invariant($"v1/{a.Id}/{a.Size}/{a.Offset}/{a.Stopped}/{string.Join(',', a.Supports)}");
        return a with { Seal = Convert.ToHexString(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(text))) };
    }

    private static ReleaseAudit? ApplyAudit(Progress h, RepairPoint p)
    {
        var q = Profile(p);
        string id = AuditId(p);
        if (SevenExcluded.Contains(id))
            q.Minimum = Math.Max(q.Minimum, 8);
        if (NineExcluded.Contains(id))
            q.Minimum = Math.Max(q.Minimum, 10);
        var entry = SharedEntry(h, p);
        if (entry != null)
            q.Minimum = Math.Max(q.Minimum, entry.Size);
        return entry;
    }

    // Optional continuation of unfinished size-eight scans from a local replay.
    // Import no search candidates, scores, discoveries or completed proofs.
    private static void ImportReleaseProgress(Progress h, string path)
    {
        if (!File.Exists(path))
            return;
        try
        {
            var rows = System.Text.Json.JsonSerializer.Deserialize<ReleaseAudit[]>(File.ReadAllText(path)) ?? [];
            h.Audits = rows.Where(a => a is { Size: 8, Stopped: false, Offset: > 0, Supports: not null } &&
                SevenExcluded.Contains(a.Id) && h.Frontier.Any(p => AuditId(p) == a.Id) &&
                a.Offset < ChooseCount(47, 8) && a.Supports.Length <= 64 && a.Supports.All(x => x > 0 && (x >> 47) == 0) &&
                SealAudit(a).Seal == a.Seal).DistinctBy(a => a.Id).ToArray();
            h.ImportedSubsets = h.Audits.Sum(x => x.Offset);
        }
        catch (System.Text.Json.JsonException) { h.AuditRestarts++; }
    }

    private static void ImportTenProgress(Progress h, string path)
    {
        if (!File.Exists(path))
            return;
        try
        {
            var rows = System.Text.Json.JsonSerializer.Deserialize<ReleaseAudit[]>(File.ReadAllText(path)) ?? [];
            foreach (var a in rows)
            {
                if (a is not { Size: 10, Stopped: false, Offset: > 0, Supports: { Length: <= 64 } } ||
                    !NineExcluded.Contains(a.Id) || a.Offset >= ChooseCount(47, 10) ||
                    a.Supports.Any(x => x == 0 || (x >> 47) != 0) || SealAudit(a).Seal != a.Seal)
                    continue;
                int index = Array.FindIndex(h.Audits, x => x.Id == a.Id);
                if (index < 0 || h.Audits[index] is not { Size: 10, Stopped: false } current ||
                    current.Offset >= a.Offset || !h.Representatives.Any(p => AuditId(p) == a.Id))
                    continue;
                h.ImportedTen += a.Offset - current.Offset;
                h.Audits[index] = a;
            }
        }
        catch (System.Text.Json.JsonException) { h.AuditRestarts++; }
    }

    private static void RestoreAudits(Progress h, int rank)
    {
        // Discard a damaged proof without discarding the search population.
        var valid = h.Audits.Where(a => a.Size >= 1 && a.Size <= Math.Min(rank, AuditLimit + 1) &&
            a.Offset >= 0 && a.Offset < ChooseCount(rank, a.Size) && a.Supports.Length <= 64 &&
            a.Supports.All(m => m != 0 && (m >> rank) == 0) && SealAudit(a).Seal == a.Seal).ToArray();
        h.AuditRestarts += h.Audits.Length - valid.Length;
        // A completed level has only smaller supports. Preserve a true
        // survivor, including one found at the first position.
        h.Audits = rank != 47 ? valid : valid.Select(a =>
            a is { Size: >= 11 and <= AuditLimit, Offset: 0, Stopped: true } &&
                a.Supports.All(m => BitOperations.PopCount(m) < a.Size)
                ? SealAudit(a with { Stopped = false }) : a).ToArray();
        if (rank == 47)
        {
            RefreshClasses(h);
            RecheckTwelve(h);
        }
        foreach (var p in h.Frontier)
            ApplyAudit(h, p);
    }

    // If every pair-product matrix has independent columns, every subset does
    // too. For k releases plus a rank-one residual, independence in even one
    // single mode then proves unfolding rank k+1. Never assume this condition.
    private static bool IndependentPairs(int[] f, int[] missing)
    {
        int rows = f.Length / Width + 1;
        for (int axis = 0; axis < 3; axis++)
        {
            var a = new int[rows * 256];
            for (int t = 0; t < rows; t++)
            {
                var v = t == 0 ? missing : f;
                int off = t == 0 ? 0 : (t - 1) * Width;
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                        a[t * 256 + i * 16 + j] = (int)((long)v[off + axis * 16 + i] *
                            v[off + (axis + 1) % 3 * 16 + j] % Prime);
            }
            if (FieldMatrixRank(a, rows, 256) != rows)
                return false;
        }
        return true;
    }

    private sealed class AuditProjection
    {
        public readonly int[] Residual;
        public readonly Lazy<int[]?> Independent;
        private readonly Lazy<int[]> slices;
        public int[] Slices => slices.Value;
        public AuditProjection(RepairPoint point)
        {
            Residual = GridResidual(point.Values, point.D);
            slices = new(() => ProjectExterior(point.Values, Residual));
            Independent = new(() =>
            {
                var missing = MissingDirections(Residual);
                return missing != null && IndependentPairs(point.Values, missing) ? missing : null;
            });
        }
    }

    private sealed record AuditBatch(ReleaseAudit Entry, long Checked, long Dependent, bool Advanced, bool Survivor, long Symmetric, long Prior);
    private static AuditBatch ScanReleases(RepairPoint point, ReleaseAudit state, long limit, int milliseconds,
        int targetRank = 47, int[]? symmetry = null, PriorPrefix[]? prefixes = null, AuditProjection? projection = null)
    {
        int rank = point.Values.Length / Width, size = state.Size, extra = targetRank - rank;
        projection ??= new(point);
        int[] residual = projection.Residual;
        int[]? matrix = null;
        int[]? missing = extra == 0 ? projection.Independent.Value : null;
        bool fast = missing != null;
        int[]?[] pivots = new int[48][];
        int[][] scratch = Enumerable.Range(0, 3 * (size + 1)).Select(_ => new int[16]).ToArray();
        int[] indices = new int[size];
        int Push(int depth, int axis, int term)
        {
            int[] row = scratch[3 * depth + axis];
            var f = term < 0 ? missing! : point.Values;
            Array.Copy(f, Math.Max(0, term) * Width + axis * 16, row, 0, 16);
            for (int j = 0; j < 16; j++)
            {
                if (row[j] % Prime == 0)
                    continue;
                int slot = axis * 16 + j;
                if (pivots[slot] is not { } v)
                {
                    pivots[slot] = row;
                    return slot;
                }
                long a = row[j], b = v[j];
                for (int l = j + 1; l < 16; l++)
                    row[l] = (int)((b * row[l] - a * v[l]) % Prime);
            }
            return -1;
        }

        long symmetric = 0, prior = 0;
        var fixedThrough = new ulong[rank];
        if (symmetry != null)
        {
            ulong assigned = 0;
            for (int i = 0; i < rank; i++)
            {
                assigned |= 1UL << symmetry[i];
                ulong known = assigned & ((1UL << (i + 1)) - 1);
                fixedThrough[i] = (1UL << BitOperations.TrailingZeroCount(~known)) - 1;
            }
        }
        long skip = state.Offset, count = 0, dependent = 0;
        bool stop = false, survivor = false;
        var supports = state.Supports.ToList();
        var timer = Stopwatch.StartNew();
        // Entire lexicographic subtrees can be skipped on restart. The cursor
        // counts leaves, never prefixes. A survivor ends the lower-bound proof.
        void Visit(int depth, int first, int dep, ulong maskSoFar, ulong image)
        {
            for (int i = first; !stop && i <= rank - size + depth; i++)
            {
                if (skip > 0)
                {
                    long block = ChooseCount(rank - i - 1, size - depth - 1);
                    if (skip >= block)
                    {
                        skip -= block;
                        continue;
                    }
                }
                ulong subset = maskSoFar | (1UL << i);
                ulong mapped = symmetry == null ? 0 : image | (1UL << symmetry[i]);
                if (symmetry != null && depth + 1 < size && Earlier(mapped & fixedThrough[i], subset & fixedThrough[i]))
                {
                    // All completions map to earlier subsets. Only skip the
                    // portion beyond the checkpoint, including partial subtrees.
                    long leaves = Math.Min(limit - count, ChooseCount(rank - i - 1, size - depth - 1) - skip);
                    skip = 0;
                    symmetric += leaves;
                    count += leaves;
                    stop = count >= limit;
                    continue;
                }
                indices[depth] = i;
                bool last = depth + 1 == size;
                int x = (dep & 1) == 0 ? Push(depth + 1, 0, i) : -1;
                int y = (dep & 2) == 0 && (!last || x < 0) ? Push(depth + 1, 1, i) : -1;
                int z = (dep & 4) == 0 && (!last || x < 0 && y < 0) ? Push(depth + 1, 2, i) : -1;
                int mask = (x < 0 ? 1 : 0) | (y < 0 ? 2 : 0) | (z < 0 ? 4 : 0);
                if (!last)
                    Visit(depth + 1, i + 1, mask, subset, mapped);
                else
                {
                    count++;
                    if (symmetry != null && Earlier(mapped, subset))
                        symmetric++;
                    else if (mask == 7 && prefixes is { Length: > 0 } &&
                        prefixes.Any(p => Earlier(TranslateMask(subset, p.Terms), p.Boundary)))
                        prior++;
                    else if (mask == 7)
                    {
                        dependent++;
                        bool ruledOut = size >= 10 && size + extra < 24 &&
                            ProjectedWitness(projection.Slices, rank, indices, size + extra, matrix ??= new int[48 * 48]) != 0;
                        survivor = !ruledOut && AuditPossible(LocalTensor(point.Values, residual, indices), size + extra);
                        if (fast || survivor)
                        {
                            if (survivor || supports.Count < 64 || MixGroup(subset) % 128 == 0)
                            {
                                if (supports.Count == 64)
                                    supports.RemoveAt(0);
                                supports.Add(subset);
                            }
                        }
                    }
                    stop = survivor || count >= limit || ((count % 8192 == 0 || mask == 7) &&
                        timer.ElapsedMilliseconds >= milliseconds);
                }
                if (x >= 0)
                    pivots[x] = null;
                if (y >= 0)
                    pivots[y] = null;
                if (z >= 0)
                    pivots[z] = null;
            }
        }
        if (fast)
            for (int axis = 0; axis < 3; axis++)
                if (Push(0, axis, -1) < 0)
                    fast = false;
        Visit(0, 0, fast ? 0 : 7, 0, 0);
        long next = state.Offset + count;
        bool advanced = !survivor && next == ChooseCount(rank, size);
        int width = advanced ? size + 1 : size;
        bool done = survivor || width > (fast ? AuditLimit : rank == 47 ? 4 : 3);
        var result = new ReleaseAudit(state.Id, width, advanced ? 0 : survivor ? next - 1 : next, done, supports.ToArray());
        return new(SealAudit(result), count - symmetric - prior, dependent, advanced, survivor, symmetric, prior);
    }

    // A timed-out shard leaves a gap. Only commit the contiguous prefix,
    // including the first surviving set and its support if one exists.
    private static AuditBatch ScanParallel(RepairPoint point, ReleaseAudit entry, int[]? symmetry,
        PriorPrefix[] prefixes, int workers, int span = 8192, int milliseconds = 1500, AuditProjection? projection = null)
    {
        long remaining = ChooseCount(point.Values.Length / Width, entry.Size) - entry.Offset;
        int count = (int)Math.Min(workers, (remaining + span - 1) / span);
        projection ??= new(point);
        var parts = new AuditBatch[count];
        Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = workers }, i =>
        {
            var start = entry with { Offset = entry.Offset + (long)i * span, Supports = [] };
            parts[i] = ScanReleases(point, start, span, milliseconds, 47, symmetry, prefixes, projection);
        });
        long checks = 0, dependent = 0, skips = 0, prior = 0;
        var supports = entry.Supports.ToList();
        for (int i = 0; i < count; i++)
        {
            var part = parts[i];
            checks += part.Checked;
            dependent += part.Dependent;
            skips += part.Symmetric;
            prior += part.Prior;
            supports.AddRange(part.Entry.Supports);
            if (part.Survivor || part.Advanced || part.Checked + part.Symmetric + part.Prior < span || i == count - 1)
            {
                var row = SealAudit(part.Entry with { Supports = supports.TakeLast(64).ToArray() });
                return new(row, checks, dependent, part.Advanced, part.Survivor, skips, prior);
            }
        }
        throw new InvalidOperationException("Empty release audit");
    }

    private static AuditBatch ScanLargeReleases(RepairPoint point, ReleaseAudit entry, int[]? symmetry,
        PriorPrefix[] prefixes, int workers)
    {
        var timer = Stopwatch.StartNew();
        long checks = 0, dependent = 0, symmetric = 0, prior = 0;
        int span = 8192;
        var projection = new AuditProjection(point);
        while (true)
        {
            var batch = ScanParallel(point, entry, symmetry, prefixes, workers, span, projection: projection);
            checks += batch.Checked;
            dependent += batch.Dependent;
            symmetric += batch.Symmetric;
            prior += batch.Prior;
            entry = batch.Entry;
            if (batch.Advanced || batch.Survivor || timer.ElapsedMilliseconds >= 450)
                return new(entry, checks, dependent, batch.Advanced, batch.Survivor, symmetric, prior);
            // Increase granularity only where few subsets require costly wedge tests.
            span = batch.Dependent * 1000 < batch.Checked ? Math.Min(span * 2, 524288) : 8192;
        }
    }

    // CPU workers read immutable coefficients. Only the main search thread
    // publishes a completed, checksummed chunk into a checkpoint.
    private sealed class ReleaseWorker
    {
        private Task<AuditBatch>? pending;
        private Progress? owner;
        private long turns;
        public void Tick(Progress[] history, int[] ranks, int ceiling, bool finish = false)
        {
            if (pending != null)
            {
                if (!finish && !pending.IsCompleted)
                    return;
                var result = pending.GetAwaiter().GetResult();
                pending = null;
                var h = owner!;
                h.SymmetrySkips += result.Symmetric;
                h.PrefixSkips += result.Prior;
                int size = result.Entry.Size - (result.Advanced ? 1 : 0);
                if (size == 10)
                    h.TenChecks += result.Checked;
                if (size == 11)
                {
                    h.ElevenChecks += result.Checked;
                    h.ElevenSymmetry += result.Symmetric;
                    h.ElevenPrefixes += result.Prior;
                }
                if (size == 12)
                {
                    h.TwelveChecks += result.Checked;
                    h.TwelveSymmetry += result.Symmetric;
                    h.TwelvePrefixes += result.Prior;
                }
                h.AuditSubsets += result.Checked;
                h.AuditDependent += result.Dependent;
                if (result.Advanced)
                    h.AuditLevels++;
                if (result.Survivor)
                {
                    h.AuditSurvivors++;
                    h.ReadyAudits = [.. h.ReadyAudits.TakeLast(15), result.Entry.Id];
                }
                h.Audits = h.Audits.Where(a => a.Id != result.Entry.Id).Append(result.Entry).TakeLast(160).ToArray();
                foreach (var p in h.Representatives.Concat(h.Frontier))
                    ApplyAudit(h, p);
            }
            if (finish)
                return;
            bool other = ++turns % 5 == 0;
            foreach (int slot in Enumerable.Range(0, ranks.Length).Where(i => ranks[i] < ceiling)
                         .OrderBy(i => other ? history[i].AuditSubsets : 47 - ranks[i]))
            {
                var h = history[slot];
                if (ranks[slot] == 47)
                    RefreshClasses(h);
                var work = h.Representatives.Concat(h.Frontier).Concat(h.Bases.Take(2).Select(x => x.Point)).Concat(h.Fewest.Take(1))
                    .Select(p => Representative(h, p)).DistinctBy(AuditId).Select(p => (Point: p, Audit: ApplyAudit(h, p)))
                    .Where(x => x.Audit?.Stopped != true && Profile(x.Point).Minimum > 0 &&
                        (Profile(x.Point).Minimum <= (ranks[slot] == 47 ? 4 : 3) ||
                         ranks[slot] == 47 && Profile(x.Point).Bound == 1 && Profile(x.Point).Minimum <= AuditLimit))
                    .OrderBy(x => x.Audit?.Size ?? Profile(x.Point).Minimum).ThenBy(x => x.Audit?.Offset ?? 0).FirstOrDefault();
                if (work.Point == null)
                    continue;
                var point = work.Point;
                var entry = work.Audit ?? new ReleaseAudit(AuditId(point), Profile(point).Minimum, 0, false, []);
                owner = h;
                var symmetry = h.Symmetries.GetValueOrDefault(entry.Id);
                var prefixes = OtherPrefixes(h, entry, ranks[slot]);
                int workers = Math.Clamp(Environment.ProcessorCount / 5, 1, 6);
                pending = Task.Run(() => entry.Size >= 11
                    ? ScanLargeReleases(point, entry, symmetry, prefixes, workers)
                    : ScanReleases(point, entry, 24000000, 650, 47, symmetry, prefixes));
                return;
            }
        }
    }
}
