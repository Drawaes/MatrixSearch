using System.Diagnostics;

internal static partial class RankGpu
{
    // Independent CPU elimination of the projected matrices for CUDA cross-checks.
    private static int CpuGroupFilter(int[] planes, int rank, ReadOnlySpan<int> slots)
    {
        int k = slots.Length;
        Span<int> m = stackalloc int[256];
        for (int l = 0; l < 3; l++)
        {
            int p = l * (rank + 1) * 256;
            for (int i = 0; i < 256; i++)
            {
                int a = planes[p + rank * 256 + i];
                foreach (int t in slots)
                    a += planes[p + t * 256 + i];
                m[i] = Mod(a, Prime);
            }
            int pivot = 0;
            for (; pivot <= k; pivot++)
            {
                int row = pivot;
                while (row < 16 && m[row * 16 + pivot] == 0)
                    row++;
                if (row == 16)
                    break;
                for (int j = pivot; j <= k; j++)
                    (m[pivot * 16 + j], m[row * 16 + j]) = (m[row * 16 + j], m[pivot * 16 + j]);
                long inv = Inverse(m[pivot * 16 + pivot]);
                for (int i = pivot + 1; i < 16; i++)
                {
                    long factor = m[i * 16 + pivot] * inv % Prime;
                    for (int j = pivot; j <= k; j++)
                        m[16 * i + j] = Mod(m[16 * i + j] - factor * m[16 * pivot + j], Prime);
                }
            }
            if (pivot > k)
                return l + 1;
        }
        return 0;
    }

    private static void TestGroups(double[] source)
    {
        Random rng = new(14);
        int[] control = RepairControl(source, 0, out int d)!;
        int[] f = DropProducts(control, d, 47, rng, false);
        int[] residual = GridResidual(f, d), planes = ProjectGroups(f, residual);
        TestExterior(f, d, control, rng);
        int[] missing = MissingDirections(residual) ?? throw new InvalidOperationException("Rank-one detection failed");
        if (MissingDirections(new int[4096]) != null)
            throw new InvalidOperationException("Zero residual classified as rank one");
        // Three products forming the skew-symmetric cross in the first two modes.
        // Four rank-one summands have disjoint column relations on the two axes.
        int[] cross = new int[3 * Width], extra = new int[Width];
        extra[0] = extra[16] = extra[32] = 1;
        cross[0] = cross[17] = cross[33] = 1;
        cross[Width + 1] = cross[Width + 18] = cross[Width + 32] = 1;
        cross[2 * Width + 2] = cross[2 * Width + 18] = cross[2 * Width + 33] = 1;
        int[] defect = new int[4096];
        defect[0] = 1;
        if (!SingularGroup(cross, extra, [0, 1, 2], LocalTensor(cross, defect, [0, 1, 2])) ||
           SingularGroup(f, missing, [0, 1], new int[4096]))
            throw new InvalidOperationException("Invalid singularity decision");
        int tested = 0;
        long total = ChooseCount(47, 7);
        HashSet<long> offsets = [];
        for (long cursor = 0; cursor < total;)
        {
            var (offset, length) = GroupChunk(47, 7, cursor);
            if (!offsets.Add(offset) || offset + length > total || length <= 0 ||
               GroupChunk(47, 7, cursor + 1) != (offset + 1, length - 1))
                throw new InvalidOperationException("Overlapping or skipped chunks");
            cursor += length;
        }
        foreach (int k in new[] { 6, 7, 8, 9, 10, 11, 12 })
        {
            int[] slots = GroupRange(47, k, 12345, 512);
            int[] last = GroupRange(47, k, 12345 + 511, 1);
            if (!last.SequenceEqual(slots[^k..]) ||
                !GroupRange(47, k, ChooseCount(47, k) - 1, 1).SequenceEqual(Enumerable.Range(47 - k, k)))
                throw new InvalidOperationException("Skipped group at chunk boundary");
            var decisions = ScreenGroups(planes, slots, 47, k, out _);
            for (int i = 0; i < decisions.Length; i++)
                if (decisions[i] != CpuGroupFilter(planes, 47, slots.AsSpan(i * k, k)))
                    throw new InvalidOperationException("Incorrect projected CUDA rank");
            tested += decisions.Length;
            var valid = ScreenGroups(ProjectGroups(control, new int[4096]), slots, 48, k, out _);
            if (valid.Any(x => x != 0) || ViolatesSlices(LocalTensor(control, new int[4096], last), k))
                throw new InvalidOperationException("Rejected a known decomposition");
        }
        int[] transformed = RepairControl(source, 1, out int e)!;
        int[] permuted = new int[control.Length];
        for (int i = 0; i < 48; i++)
            for (int j = 0; j < Width; j++)
                permuted[(47 - i) * Width + j] = control[i * Width + j] * (j < 32 ? -1 : 1);
        ulong key = StructureKey(control, d, [0, 2]);
        TestExactSearch(source, control, d, transformed, e, permuted);
        if (key != StructureKey(transformed, e, [0, 2]) || key != StructureKey(permuted, d, [47, 45]) ||
           key == StructureKey(control, d, []))
            throw new InvalidOperationException("Structure key mismatch");
        Progress h = new();
        if (!NewStructure(h, control, d, [0, 2]) || NewStructure(h, transformed, e, [0, 2]))
            throw new InvalidOperationException("Duplicate structure accepted");
        int generated = 0;
        for (int i = 0; i < 12; i++)
            if (CompoundControl(source, rng, out _) != null)
                generated++;
        if (generated == 0)
            throw new InvalidOperationException("No compound basis changes");
        RememberRepair(h, f, d, residual, 1);
        var point = h.RepairPool[0];
        var triples = ThreeWay(point, 20, 128, rng);
        var support = PoolFor(point).Axes;
        if (triples.Length == 0 || triples.Length % 20 != 0)
            throw new InvalidOperationException("No three-axis controls");
        foreach (var group in triples.Chunk(20))
        {
            ulong mask = group.Aggregate(0UL, (m, t) => m | (1UL << t));
            if (group.Distinct().Count() != 20 || support.Any(axis => !axis.Any(c => (c & mask) == c)))
                throw new InvalidOperationException("Incomplete dependency");
        }
        var gradient = PursuitGroups(point, 16, 64, rng);
        if (gradient.Length == 0 || gradient.Chunk(16).Any(g => g.Distinct().Count() != 16))
            throw new InvalidOperationException("Repeated pursuit terms");
        var flipped = ShuffleProducts(ExpandControl(control, rng, true), rng);
        if (MergePair(flipped) is not { } reduced || reduced.Length != control.Length || VerifiedGrid(reduced, d) == null)
            throw new InvalidOperationException("Rank 49 reduction failed");
        Progress copy = h.Snapshot();
        double ms = 0;
        SearchGroups(h, 47, 2, rng, ref ms);
        ValidateGroups(h, 47);
        if (copy.Routes[0].Visits != 0 || h.Routes[0].Visits != 1 || copy.GroupLanes[0].Cursor != 0 || h.GroupLanes[0].Cursor == 0)
            throw new InvalidOperationException("Group snapshot mutated");
        long priorCursor = h.GroupLanes[0].Cursor;
        var other = DropProducts(transformed, e, 47, rng, true, true);
        var alt = RememberRepair(h, other, e, GridResidual(other, e), 2);
        SwitchCursor(h, alt);
        if (h.GroupLanes[0].Cursor != 0)
            throw new InvalidOperationException("New anchor inherited a cursor");
        SwitchCursor(h, point);
        if (h.GroupLanes[0].Cursor != priorCursor || h.CursorRestores != 1)
            throw new InvalidOperationException("Cursor restore failed");
        foreach (var seed in new[] { RecursiveSeed, MixedSeed })
        {
            var wide = Array.ConvertAll(seed, v => (int)(v * 4));
            if (VerifiedGrid(wide, 4) == null)
                throw new InvalidOperationException("Invalid alternate control");
            var dropped = DropProducts(wide, 4, 34, rng, true, true);
            var lower = new Progress();
            RememberRepair(lower, dropped, 4, GridResidual(dropped, 4), 2);
            lower.GroupVisits = 3;
            lower.Routes[3] = new Route(Visits: 10);
            SearchGroups(lower, 34, 3, rng, ref ms);
            if (lower.GroupLanes[^1].Fitted != 1 || lower.MaxActive < 32)
                throw new InvalidOperationException("Wide search unavailable");
            ValidateResearch(lower, 34);
        }
        var pairs = new Progress();
        for (int i = 0; i < 10; i++)
            BlockSearch(f, d, 3, pairs, new Random(2713 + i), 3 + i % 2, true);
        if (pairs.WideBlocks.Any(b => b.Tested == 0))
            throw new InvalidOperationException("No multi-product controls");
        Console.WriteLine($"Validated {pairs.ModularLifts} GPU block scores on the rank-47 fixture.");
        var recover = GroupControl(source, 7, 0, 256);
        if (recover.Exact == null || !Exact(recover.Exact))
            throw new InvalidOperationException("Local recovery failed");
        Console.WriteLine($"Verified {tested} CUDA filter decisions, positive controls, structure keys, cursors and seven-product recovery.");
    }

    internal static void GroupBenchmark(string[] args)
    {
        if (args.Length != 2)
            throw new ArgumentException("Supply one saved repair point JSON file");
        var p = System.Text.Json.JsonSerializer.Deserialize<RepairPoint>(File.ReadAllText(args[1]))
            ?? throw new InvalidDataException();
        int rank = p.Values.Length / Width;
        if (rank is < 34 or > 47)
            throw new InvalidDataException();
        Progress h = new() { RepairPool = [p] };
        ValidateRepair(h, rank);
        double ms = 0;
        var timer = Stopwatch.StartNew();
        for (int round = 0; round < 96; round++)
        {
            if (SearchGroups(h, rank, round, new Random(712 + round), ref ms) is { } solution)
            {
                string directory = Path.Combine("results", "group-proof-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(directory);
                SaveSolution(directory, new(rank, round, -1, 0, 0, "group benchmark", 0,
                    Array.ConvertAll(solution, v => (double)v / Scale)), solution);
                Console.WriteLine(directory);
                break;
            }
        }
        ValidateGroups(h, rank);
        Console.WriteLine(System.Text.Json.JsonSerializer.Serialize(new
        {
            elapsedMs = timer.Elapsed.TotalMilliseconds,
            groups = GroupSummary(h)
        }));
    }

    // Every selected product is damaged in all three legs at the same tensor
    // coordinate. Only the locations of the products, not their values, are supplied.
    private static LocalFit GroupControl(double[] source, int k, int trial, int count)
    {
        int[] control = RepairControl(source, trial % 2 == 0 ? 0 : 1 + trial * 5, out int d)!;
        Random rng = new(31911 + trial);
        int[] slots = Enumerable.Range(0, 48).ToArray();
        rng.Shuffle(slots);
        slots = slots[..k];
        int[] broken = (int[])control.Clone();
        for (int leg = 0; leg < 3; leg++)
        {
            int coordinate = leg * 16 + rng.Next(16);
            foreach (int t in slots)
            {
                int site = t * Width + coordinate;
                int a = broken[site];
                int delta = trial >= 4 ? d / 2 : 1;
                broken[site] = a == 0 ? delta : Math.Abs(a) == delta ? -a : a - Math.Sign(a) * delta;
            }
        }
        int[] residual = GridResidual(broken, d);
        if (!residual.AsSpan().ContainsAnyExcept(0))
            throw new InvalidOperationException("Undamaged group");
        var local = LocalTensor(broken, residual, slots);
        int[] decision = [0];
        ScreenExterior(broken, residual, slots, k, decision);
        if (decision[0] != 0 || k <= 15 && ScreenGroups(ProjectGroups(broken, residual), slots, 48, k, out _)[0] != 0 ||
            k <= 16 && ViolatesSlices(local, k))
            throw new InvalidOperationException("Eliminated solvable group");
        var fit = FitLocal(broken, d, slots, local, new Random(34601 + trial), count, 24);
        if (fit.Exact is { } answer && (!Exact(answer) || !HasProducts(answer)))
            throw new InvalidOperationException("Invalid group recovery");
        return fit;
    }

    private static void BenchmarkGroups(double[] source, List<object> rows)
    {
        const int cases = 8, starts = 2048;
        foreach (int k in Enumerable.Range(7, 14))
        {
            int recovered = 0, hard = 0;
            double ms = 0;
            var timer = Stopwatch.StartNew();
            for (int i = 0; i < cases; i++)
            {
                var fit = GroupControl(source, k, i, starts);
                ms += fit.Milliseconds;
                if (fit.Exact != null)
                {
                    recovered++;
                    if (i >= 4)
                        hard++;
                }
            }
            rows.Add(new
            {
                sites = 3 * k,
                products = k,
                recovered,
                cases,
                hard,
                hardCases = 4,
                knownGroup = true,
                starts,
                initialSweeps = 24,
                maxSweeps = 2048,
                RepairGpuMs = ms,
                elapsedMs = timer.Elapsed.TotalMilliseconds
            });
        }
    }
}
