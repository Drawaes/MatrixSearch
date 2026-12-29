using System.Diagnostics;
using System.Numerics;

internal static partial class RankGpu
{
    // The cursor names the next unprocessed auxiliary subspace and direct sum.
    // A surviving family retains its own mixed-radix basis cursor.
    internal sealed record ExtensionJob(int Index, int Aux = 0, int[]? Digits = null, int[]? Legs = null,
        long Branch = 0, int Basis = -1, int Pilot = 0);
    internal sealed record ExtensionRun
    {
        public int Next { get; init; }
        public ExtensionJob? Active { get; init; }
        public ExtensionJob[] Pending { get; init; } = [];
        public int Quantum { get; init; }
        public long Dispatches { get; init; }
        public long BranchResumes { get; init; }
        public long Resumes { get; init; }
        public long Completed { get; init; }
        public long Rows { get; init; }
        public long Compatible { get; init; }
        public long Choices { get; init; }
        public long Direct { get; init; }
        public long Deficient { get; init; }
        public long PencilRejected { get; init; }
        public long AnnihilatorRejected { get; init; }
        public long CoupledRejected { get; init; }
        public long SchurRejected { get; init; }
        public long Families { get; init; }
        public long Survived { get; init; }
        public long Branches { get; init; }
        public long BranchPass { get; init; }
        public long Empty { get; init; }
        public long PilotPass { get; init; }
        public SumSearch Results { get; init; } = new();
    }
    private static partial class Pencils
    {
        private sealed record Pivot(int Direction, int[] Matrix);
        private sealed record Corner(int Dimension, int[] Singular, Pivot[] Pivots)
        {
            public int Required => 6 - Singular.Length;
        }

        static int Dim(int[] rows) => Reduce(rows, stackalloc int[8]);

        // Project onto the first two rows and columns outside the visible 6x6
        // rectangle. A full 2x2 corner fixes the visible part at hidden rank two.
        static Corner? CornerData(ushort[] data)
        {
            var directions = new List<int>();
            var singular = new List<int>();
            var pivots = new List<Pivot>();
            var rows = new int[8];
            var thin = new int[8];
            for (int j = 0; j < 364; j++)
            {
                int v = contractions[0][j];
                for (int i = 0; i < 8; i++)
                    thin[i] = (rows[i] = data[64 + 8 * j + i]) & 771;
                int d = Dim(thin[..2]);
                if (d == 2)
                {
                    int a = At(rows[0], 0), b = At(rows[0], 1), c = At(rows[1], 0), e = At(rows[1], 1);
                    int det = (a * e - b * c + 6) % 3;
                    var z = new int[8];
                    for (int i = 2; i < 8; i++)
                    {
                        int x = At(rows[i], 0), y = At(rows[i], 1);
                        int u = (x * e - y * c + 6) * det % 3, w = (a * y - b * x + 6) * det % 3;
                        z[i] = Plus(rows[i], Neg(Plus(Scaled(rows[0], u), Scaled(rows[1], w))));
                    }
                    pivots.Add(new(v, z));
                }
                else
                {
                    int bound = Dim(rows[..2]) + Dim(thin) - d;
                    if (bound == 0)
                        return null; // The six hidden coordinates may be dependent.
                    if (bound > 2)
                        continue;
                    if (Dim([.. singular, v]) > singular.Count)
                        singular.Add(v);
                }
                directions.Add(v);
            }
            return new(Dim(directions.ToArray()), singular.ToArray(), pivots.ToArray());
        }

        // Use both full leg spans, even if their sum has lower rank. After
        // elimination each pivot must be in the sum of these rectangles.
        static bool SupportsPivots(Corner corner, int[] f, int[][] groups)
        {
            if (corner.Dimension < 6)
                return false;
            if (corner.Required == 0)
                return true;
            var piv = new int[64][];
            bool Insert(int[] rows, bool admit)
            {
                for (int i = 2; i < 8; i++)
                {
                    while (rows[i] != 0)
                    {
                        int j = BitOperations.TrailingZeroCount((uint)((rows[i] & 255) | (rows[i] >> 8)));
                        var row = piv[8 * i + j];
                        if (row == null)
                        {
                            if (!admit)
                                return false;
                            if (At(rows[i], j) == 2)
                                for (int k = i; k < 8; k++)
                                    rows[k] = Neg(rows[k]);
                            piv[8 * i + j] = rows;
                            return true;
                        }
                        int t = 3 - At(rows[i], j);
                        for (int k = i; k < 8; k++)
                            rows[k] = Plus(rows[k], Scaled(row[k], t));
                    }
                }
                return true;
            }
            foreach (var g in groups)
                foreach (int a in g)
                    foreach (int b in g)
                    {
                        int left = Leg(f, a, 1), right = Leg(f, b, 2);
                        var rows = new int[8];
                        for (int i = 2; i < 8; i++)
                            rows[i] = Scaled(right, At(left, i));
                        Insert(rows, true);
                    }
            var basis = corner.Singular.ToList();
            var tmp = new int[8];
            foreach (var z in corner.Pivots)
            {
                z.Matrix.CopyTo(tmp, 0);
                if (!Insert(tmp, false) || Dim([.. basis, z.Direction]) == basis.Count)
                    continue;
                basis.Add(z.Direction);
                if (basis.Count == 6)
                    return true;
            }
            return false;
        }

        static float[] ChartTensor(Restriction item) => Tensor(MapTerms(FieldControl(3), item.Map, false));
        sealed record ExtensionOrder(Restriction[] Items, int Excluded, int Compulsory, int Unrestricted);
        static readonly Lazy<ExtensionOrder> order8 = new(BuildOrder);
        static ExtensionOrder BuildOrder()
        {
            var first = new List<(Restriction R, int Need)>();
            var rest = new List<Restriction>();
            int excluded = 0, free = 0;
            // The two explicit pilot families are replayed first. They are
            // treated as inputs and receive every check, including both slices.
            var all = pairs.Value.Cases.Where(q => q.Map.Visible == 8).ToArray();
            foreach (var item in all)
            {
                if (item.Map.Left == 2 && item.Map.Right == 2)
                {
                    var corner = CornerData(ContractInput(ChartTensor(item), 2, 8));
                    if (corner is { Dimension: < 6 })
                    {
                        excluded++;
                        continue;
                    }
                    if (corner is { Required: > 0 })
                    {
                        first.Add((item, corner.Required));
                        continue;
                    }
                    free++;
                }
                rest.Add(item);
            }
            var preferred = first.OrderByDescending(t => t.Need).Select(t => t.R).ToArray();
            var broad = rest.OrderBy(r => unchecked((uint)r.Index * 2654435761u)).ToArray();
            List<Restriction> items = [all.Single(q => q.Index == 6469)];
            for (int i = 0; i < broad.Length || i < preferred.Length; i++)
            {
                if (i < preferred.Length)
                    items.Add(preferred[i]);
                if (i < broad.Length)
                    items.Add(broad[i]);
            }
            return new(items.ToArray(), excluded, first.Count, free);
        }

        static readonly int[][] pilotLegs = [
            [49188,33904,1064,244,196,240,10244,62464,57360,25616,26640,24732,32840,13384,16,128],
            [9304,4132,32792,43008,92,37920,16572,12428,57368,58384,5344,7264,32840,13384,8200,2112]
        ];

        // Index ternary subspaces by their unique row-reduced matrices. Decode
        // on demand so a checkpoint need never replay preceding choices.
        sealed record Stratum(int[] Columns, (int, int)[] Free, int Count);
        static readonly Dictionary<(int, int), Stratum[]> strata = [];
        static Stratum[] Strata(int n, int k)
        {
            if (strata.TryGetValue((n, k), out var result))
                return result;
            if (n > 8 || k < 0 || k > n)
                throw new InvalidDataException("Invalid subspace dimensions");
            List<Stratum> parts = [];
            for (int mask = 0; mask < (1 << n); mask++)
            {
                if (BitOperations.PopCount((uint)mask) != k)
                    continue;
                var cols = Enumerable.Range(0, n).Where(j => (mask >> j & 1) != 0).ToArray();
                var cells = (from i in Enumerable.Range(0, k)
                             from j in Enumerable.Range(0, n)
                             where j > cols[i] && (mask >> j & 1) == 0
                             select (i, j)).ToArray();
                parts.Add(new(cols, cells, checked((int)Math.Pow(3, cells.Length))));
            }
            return strata[(n, k)] = parts.ToArray();
        }
        static int[] Unrank(int[] space, int dim, int index)
        {
            foreach (var block in Strata(space.Length, dim))
            {
                if (index >= block.Count)
                {
                    index -= block.Count;
                    continue;
                }
                var rows = block.Columns.Select(i => space[i]).ToArray();
                foreach (var (i, j) in block.Free)
                {
                    rows[i] = Plus(rows[i], Scaled(space[j], index % 3));
                    index /= 3;
                }
                return rows;
            }
            throw new InvalidDataException("Invalid extension cursor");
        }

        sealed class Chart8
        {
            public readonly Restriction Item;
            public readonly int[] Tags;
            public readonly int[][] Groups;
            public readonly float[] Target;
            public readonly ushort[] Data;
            public readonly Corner? Cut;
            public readonly Hidden Hidden;
            public readonly int X, Y, Total;
            readonly bool flip;
            readonly int[] left, right, vars;
            int aux = -1;
            int[]? a, b;
            int[][]? kernels;
            int[] sizes = [];
            public Chart8(Restriction item)
            {
                Item = item;
                Tags = Enumerable.Range(0, 8).Select(j => Leg(item.Seeds[0], j, 0)).ToArray();
                Groups = Enumerable.Range(0, 8).GroupBy(j => Tags[j]).OrderByDescending(g => g.Count()).Select(g => g.ToArray()).ToArray();
                Target = ChartTensor(item);
                Data = ContractInput(Target, 2, 8);
                X = 8 - Math.Min(item.Map.Left, item.Map.Right);
                Y = 8 - Math.Max(item.Map.Left, item.Map.Right);
                Hidden = new Hidden(Target, item.Map.Left, item.Map.Right);
                flip = item.Map.Left > item.Map.Right;
                if (X == 6 && Y == 6)
                    Cut = CornerData(Data);
                int[] Slice(int k)
                {
                    var rows = Enumerable.Range(0, 8).Select(i => Encode(Enumerable.Range(0, 8)
                        .Select(j => (int)Target[64 * k + 8 * i + j]).ToArray())).ToArray();
                    if (flip)
                        rows = Transpose(rows);
                    if (rows.Take(8 - X).Any(v => v != 0) || rows.Any(v => (v & ((1 << (8 - Y)) - 1) * 257) != 0))
                        throw new InvalidDataException("Invalid chart support");
                    return [.. rows.Skip(8 - X), .. new int[8 - X]];
                }
                left = Slice(0);
                right = Slice(1);
                if (X == 8)
                {
                    vars = [];
                    Total = 1;
                    return;
                }
                int[] columns = [.. Transpose(left), .. Transpose(right)];
                List<int> basis = [], free = [];
                for (int j = 0; j < 16; j++)
                    if (j % 8 >= 8 - Y)
                    {
                        if (Dim([.. basis, columns[j]]) > basis.Count)
                            basis.Add(columns[j]);
                        else
                            free.Add(j);
                    }
                vars = free.ToArray();
                if (vars.Length > 8 || X < 6)
                    throw new InvalidDataException("Unexpected extension dimension");
                for (int k = 0; k <= 8 - X; k++)
                    Total += Strata(vars.Length, k).Sum(t => t.Count);
            }

            bool Prepare(int pos)
            {
                if (pos == aux)
                    return kernels != null;
                aux = pos;
                kernels = null;
                a = left.ToArray();
                b = right.ToArray();
                // Row operations on the extra coordinates remove the old row
                // space. Include both the zero coset and deficient extensions.
                for (int k = 0; k <= 8 - X; k++)
                {
                    int n = Strata(vars.Length, k).Sum(t => t.Count);
                    if (pos >= n)
                    {
                        pos -= n;
                        continue;
                    }
                    var rows = Unrank(unit[..vars.Length], k, pos);
                    for (int i = 0; i < k; i++)
                        for (int j = 0; j < vars.Length; j++)
                        {
                            int z = vars[j];
                            var dest = z < 8 ? a : b;
                            dest[X + i] = Plus(dest[X + i], Scaled(1 << (z % 8), At(rows[i], j)));
                        }
                    break;
                }
                var parts = new int[Groups.Length][];
                for (int g = 0; g < Groups.Length; g++)
                {
                    int t = Tags[Groups[g][0]];
                    int[] mat = a.Zip(b, (r, s) => Plus(Scaled(r, At(t, 1)), Neg(Scaled(s, At(t, 0))))).ToArray();
                    parts[g] = Null(Transpose(mat));
                    if (parts[g].Length < Groups[g].Length)
                        return false;
                }
                // Every subset of the tag kernels must span enough rows.
                for (int mask = 1; mask < (1 << Groups.Length); mask++)
                {
                    if (BitOperations.PopCount((uint)mask) < 2)
                        continue;
                    var ids = Enumerable.Range(0, Groups.Length).Where(j => (mask >> j & 1) != 0).ToArray();
                    if (Dim(ids.SelectMany(j => parts[j]).ToArray()) < ids.Sum(j => Groups[j].Length))
                        return false;
                }
                kernels = parts;
                sizes = parts.Select((p, i) => Strata(p.Length, Groups[i].Length).Sum(t => t.Count)).ToArray();
                return true;
            }

            public ExtensionJob Advance(ExtensionJob job, ref ExtensionRun stats)
            {
                bool first = job.Digits == null;
                if (first)
                    stats = stats with { Rows = stats.Rows + 1 };
                if (!Prepare(job.Aux))
                    return job with { Aux = job.Aux + 1, Digits = null };
                if (first)
                    stats = stats with { Compatible = stats.Compatible + 1 };
                var digits = job.Digits?.ToArray() ?? new int[Groups.Length];
                int[] inverse = new int[8];
                int used = 0, g = 0;
                for (; g < Groups.Length; g++)
                {
                    var rows = Unrank(kernels![g], Groups[g].Length, digits[g]);
                    for (int i = 0; i < rows.Length; i++)
                        inverse[Groups[g][i]] = rows[i];
                    used += rows.Length;
                    if (Dim(inverse) < used)
                        break;
                }
                // If a prefix is dependent none of its suffixes can repair it.
                int digit = Math.Min(g, Groups.Length - 1);
                for (; digit >= 0; digit--)
                {
                    if (++digits[digit] < sizes[digit])
                        break;
                    digits[digit] = 0;
                }
                var next = digit < 0 ? job with { Aux = job.Aux + 1, Digits = null } : job with { Digits = digits };
                stats = stats with { Choices = stats.Choices + 1 };
                if (g != Groups.Length)
                    return next;
                stats = stats with { Direct = stats.Direct + 1 };
                // Inverse returns the columns of the inverse matrix.
                var l = Inverse(inverse).Select(v => (v & ((1 << X) - 1) * 257) << (8 - X)).ToArray();
                var r = inverse.Select((v, j) => Mul(v, At(Tags[j], 0) == 1 ? a! : b!)).ToArray();
                if (Dim(l) != X || Dim(r) != Y)
                {
                    stats = stats with { Deficient = stats.Deficient + 1 };
                    return next;
                }
                if (flip)
                    (l, r) = (r, l);
                var f = DecodeFactors(Tags, l, r);
                if (Cut != null && !SupportsPivots(Cut, f, Groups))
                {
                    stats = stats with { SchurRejected = stats.SchurRejected + 1 };
                    return next;
                }
                stats = stats with { Families = stats.Families + 1 };
                if (!FamilyPossible(f, Groups, Data, 8, true))
                    return next;
                ValidateSlices(f);
                if (!Hidden.Possible(f, Groups))
                {
                    stats = stats with { AnnihilatorRejected = stats.AnnihilatorRejected + 1 };
                    return next;
                }
                stats = stats with { Survived = stats.Survived + 1 };
                return next with { Legs = [.. l, .. r] };
            }
            public void ValidateSlices(int[] f)
            {
                if (!Tensor(f).AsSpan(0, 128).SequenceEqual(Target.AsSpan(0, 128)))
                    throw new InvalidDataException("Extension changed a defining slice");
            }
        }

        // Equal-tag basis changes modulo independent column scalings and
        // permutations. Columns and their duals act on opposite legs.
        sealed record Frame(int[] Left, int[] Right);
        static readonly Lazy<Frame[]>[] frames = Enumerable.Range(0, 5).Select(n => new Lazy<Frame[]>(() => Frames(n))).ToArray();
        static Frame[] Frames(int n)
        {
            int mask = ((1 << n) - 1) * 257;
            var lines = points.Where(v => (v & mask) == v).ToArray();
            var list = new List<Frame>();
            void Pick(int[] chosen, int start)
            {
                if (chosen.Length == n)
                {
                    list.Add(new(chosen, Inverse([.. chosen, .. unit[n..]])[..n]));
                    return;
                }
                for (int j = start; j < lines.Length; j++)
                {
                    int[] more = [.. chosen, lines[j]];
                    if (Dim(more) == more.Length)
                        Pick(more, j + 1);
                }
            }
            Pick([], 0);
            return list.ToArray();
        }
        static bool ApplyFrame(int[] l, int[] r, int[] slots, int number)
        {
            var frame = frames[slots.Length].Value[number];
            int[] a = slots.Select(i => l[i]).ToArray(), b = slots.Select(i => r[i]).ToArray();
            for (int j = 0; j < slots.Length; j++)
            {
                int k = slots[j];
                l[k] = Mul(frame.Left[j], a);
                r[k] = Mul(frame.Right[j], b);
                if (l[k] == 0 || r[k] == 0)
                    return false;
            }
            return true;
        }

        static ExtensionJob BasisStep(Chart8 chart, ExtensionJob job, ref ExtensionRun run, ref CoreArm arm,
            Random rng, int count, StartIndex? db, out int[]? proof)
        {
            proof = null;
            int[] l = job.Legs![..8], r = job.Legs![8..];
            var groups = chart.Groups;
            long pos = job.Branch;
            bool valid = true;
            for (int i = 1; i < groups.Length; i++)
            {
                int len = frames[groups[i].Length].Value.Length;
                valid &= ApplyFrame(l, r, groups[i], (int)(pos % len));
                pos /= len;
            }
            if (pos != 0)
            {
                if (job.Index == 0)
                {
                    int p = job.Pilot + 1;
                    return job with { Branch = 0, Basis = -1, Legs = p == pilotLegs.Length ? null : pilotLegs[p], Pilot = p };
                }
                return job with { Legs = null, Branch = 0, Basis = -1 };
            }
            var next = job with { Branch = job.Branch + 1, Basis = -1 };
            if (job.Basis < 0)
            {
                run = run with { Branches = run.Branches + 1 };
                if (!valid)
                    return next;
                int[][] branch = [groups[0], .. groups.Skip(1).SelectMany(g => g).Select(i => new[] { i })];
                if (!FamilyPossible(DecodeFactors(chart.Tags, l, r), branch, chart.Data, 8))
                    return next;
                run = run with { BranchPass = run.BranchPass + 1 };
                return job with { Basis = 0 };
            }
            if (!valid)
                throw new InvalidDataException("Invalid stored extension branch");
            if (job.Basis + 1 < frames[groups[0].Length].Value.Length)
                next = job with { Basis = job.Basis + 1 };
            if (!ApplyFrame(l, r, groups[0], job.Basis))
            {
                run = run with { Empty = run.Empty + 1 };
                return next;
            }
            var f = DecodeFactors(chart.Tags, l, r);
            chart.ValidateSlices(f);
            var s = run.Results;
            if (!chart.Hidden.Possible(f, singletons8))
            {
                run = run with { CoupledRejected = run.CoupledRejected + 1 };
                return next;
            }
            proof = EvaluateSpan(chart.Item, chart.Target, chart.Data, f, ref s, ref arm, rng, count, db);
            if (s.OriginalErrors < run.Results.OriginalErrors)
                arm = arm with { Records = arm.Records + 1, LastRecord = arm.Visits + 1 };
            run = run with { Results = s, PilotPass = run.PilotPass + (job.Index == 0 ? s.Screened - run.Results.Screened : 0) };
            return next;
        }

        static readonly int[][] singletons8 = Enumerable.Range(0, 8).Select(i => new[] { i }).ToArray();
        static int ResumeIndex(ExtensionRun run, int total)
        {
            int n = run.Pending.Length;
            if (n == 0)
                return -1;
            long slot = run.Dispatches;
            bool fresh = n >= 3000 ? slot % 8 == 7 : n >= 512 ? slot % 4 == 3 : slot % 4 != 3;
            if (fresh && run.Next < total)
                return -1;
            // At least half of all resumed jobs come from the head of the queue.
            if (run.Resumes % 2 == 0)
            {
                int branch = Array.FindIndex(run.Pending, x => x.Legs != null);
                if (branch >= 0)
                    return branch;
            }
            return 0;
        }

        [ThreadStatic] static Chart8? activeChart;
        public static int[]? ExtensionRound(ref CorePlan plan, ref CoreArm arm, Random rng, int count, StartIndex? db)
        {
            var watch = Stopwatch.StartNew();
            var run = plan.Extensions;
            var items = order8.Value.Items;
            if (run.Active == null)
            {
                int index = ResumeIndex(run, items.Length);
                run = run with { Dispatches = run.Dispatches + 1 };
                if (index >= 0)
                {
                    var chosen = run.Pending[index];
                    run = run with
                    {
                        Active = chosen,
                        Pending = index == 0 ? run.Pending[1..] : [.. run.Pending.AsSpan(0, index), .. run.Pending.AsSpan(index + 1)],
                        Resumes = run.Resumes + 1,
                        BranchResumes = run.BranchResumes + (chosen.Legs != null ? 1 : 0)
                    };
                }
                else if (run.Next < items.Length)
                {
                    var task = new ExtensionJob(run.Next, Legs: run.Next == 0 ? pilotLegs[0] : null);
                    run = run with { Active = task, Next = run.Next + 1 };
                }
                else
                    throw new InvalidOperationException("Extension catalogue exhausted");
            }
            var job = run.Active!;
            var item = items[job.Index];
            if (activeChart?.Item.Index != item.Index)
                activeChart = new Chart8(item);
            var chart = activeChart;
            if (job.Index != 0 && !chart.Hidden.Valid)
            {
                plan = plan with { Extensions = run with { Completed = run.Completed + 1, Active = null, Quantum = 0, PencilRejected = run.PencilRejected + 1 } };
                return null;
            }
            int[]? proof = null;
            bool finished;
            do
            {
                if (job.Legs != null)
                    job = BasisStep(chart, job, ref run, ref arm, rng, count, db, out proof);
                else
                    job = chart.Advance(job, ref run);
                finished = job.Legs == null && (job.Index == 0 || job.Aux >= chart.Total);
            } while (!finished && proof == null && watch.Elapsed.TotalMilliseconds < 6);
            if (finished)
                run = run with { Completed = run.Completed + 1, Active = null, Quantum = 0 };
            else if (run.Quantum >= 15)
                run = run with { Active = null, Pending = [.. run.Pending, job], Quantum = 0 };
            else
                run = run with { Active = job, Quantum = run.Quantum + 1 };
            plan = plan with { Extensions = run };
            return proof;
        }
        public static bool ExtensionsDone(ExtensionRun run) => run.Next > 0 && run.Active == null &&
            run.Pending.Length == 0 && run.Next == order8.Value.Items.Length;

        public static object ExtensionReport(ExtensionRun run)
        {
            var index = run.Active?.Index;
            var directory = order8.IsValueCreated ? order8.Value : null;
            return new
            {
                run.Next,
                run.Dispatches,
                run.BranchResumes,
                run.Resumes,
                run.Completed,
                queued = run.Pending.Length,
                profile = index is { } i ? directory?.Items[i].Index : null,
                aux = run.Active?.Aux,
                branch = run.Active?.Branch,
                basis = run.Active?.Basis,
                profiles = directory?.Items.Length - 1,
                cornerRejected = directory?.Excluded,
                compulsory = directory?.Compulsory,
                run.PencilRejected,
                run.AnnihilatorRejected,
                run.CoupledRejected,
                run.Rows,
                run.Compatible,
                run.Choices,
                run.Direct,
                run.Deficient,
                run.SchurRejected,
                run.Families,
                run.Survived,
                run.Branches,
                run.BranchPass,
                run.Empty,
                pilotScreened = run.PilotPass,
                run.Results
            };
        }

        public static void ValidateExtensions(CorePlan plan)
        {
            var run = plan.Extensions;
            var s = run.Results;
            var jobs = run.Active == null ? run.Pending : [.. run.Pending, run.Active];
            if (run.Dispatches < 0 || run.BranchResumes < 0 || run.BranchResumes > run.Resumes ||
                s.AtWeight1 + s.AtWeight2 + s.AtWeight3 + s.AtWeight4 > s.CodeRejected || s.ShortByOne > s.CodeRejected || run.Next < 0 || run.Next > 0 && run.Next > order8.Value.Items.Length || run.Quantum is < 0 or > 15 ||
                run.Completed < 0 || run.Completed + jobs.Length != run.Next || jobs.Select(j => j.Index).Distinct().Count() != jobs.Length ||
                run.Direct != run.Deficient + run.SchurRejected + run.Families || run.Survived > run.Families || run.Compatible > run.Rows ||
                s.Starts != plan.Arms[20].Starts || s.NewSpans != s.Screened || s.Screened != s.CodeRejected + s.GeometryChecks ||
                s.GeometryChecks != s.SpanRejected + s.GeometryRejected + s.Deferred + s.JointRejected + s.Fits ||
                s.Covered < 0 || s.Covered > s.DuplicateSpans + 2 * s.Screened || s.Hits < s.Lifts)
                throw new InvalidDataException("Invalid extension ledger");
            foreach (var j in jobs)
            {
                if ((uint)j.Index >= run.Next || j.Aux < 0 || j.Branch < 0 || j.Basis < -1 || j.Pilot is < 0 or > 1 ||
                   j.Digits is { Length: < 2 or > 4 } || j.Digits?.Any(v => v < 0) == true ||
                   j.Legs is { } l && (l.Length != 16 || l.Any(v => v < 0 || v > 65535 || (v & (v >> 8) & 255) != 0)) ||
                   j.Legs == null && (j.Index == 0 || j.Branch != 0 || j.Basis != -1))
                    throw new InvalidDataException("Invalid extension checkpoint");
            }
        }
    }
}
