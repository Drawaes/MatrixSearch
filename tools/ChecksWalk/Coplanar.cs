using static RankGpu;
using static RankGpu.LiveWalk;

internal static unsafe partial class WalkChecks
{
    private static int FieldDimension(IEnumerable<int[]> rows, int p)
    {
        var basis = new SortedDictionary<int, int[]>();
        foreach (var row in rows)
        {
            foreach (var (i, pivot) in basis)
            {
                int scale = row[i];
                if (scale == 0)
                    continue;
                for (int j = i; j < row.Length; j++)
                    row[j] = Mod(row[j] - pivot[j] * scale, p);
            }
            int h = Array.FindIndex(row, v => v != 0);
            if (h < 0)
                continue;
            int inv = Reciprocal(row[h], p);
            for (int j = h; j < row.Length; j++)
                row[j] = row[j] * inv % p;
            basis.Add(h, row);
        }
        return basis.Count;
    }

    private static void ReplayField(string input)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(input));
        var root = doc.RootElement;
        int p = root.GetProperty("prime").GetInt32();
        int[] f = root.GetProperty("factors").EnumerateArray().Select(x => x.GetInt32()).ToArray();
        if (p is not (7 or 11 or 13) || f.Length != 47 * Width || !HasProducts(f) ||
            f.Any(v => v < 0 || v >= p))
            throw new InvalidDataException("Invalid field factors");
        var residual = FieldResidual(f, p);
        int errors = residual.Count(v => v != 0);
        if (root.TryGetProperty("spans", out var spans))
        {
            var terms = f.Chunk(Width).ToArray();
            int missed = FieldResidual(new int[f.Length], p).Zip(residual).Count(x => x.First != 0 && x.Second != 0);
            if (missed != root.GetProperty("missed").GetInt32() || errors - missed != root.GetProperty("extra").GetInt32())
                throw new InvalidDataException("Field support mismatch");
            for (int a = 0; a < 3; a++)
            {
                var cols = terms.Select(t => t.AsSpan(16 * a, 16).ToArray());
                var pairs = terms.Select(t => Enumerable.Range(0, 256).Select(h =>
                    t[16 * ((a + 1) % 3) + h / 16] * t[16 * ((a + 2) % 3) + h % 16] % p).ToArray());
                var unfold = Enumerable.Range(0, 16).Select(i => Enumerable.Range(0, 256).Select(h =>
                    residual[SliceIndex(a, i, h / 16, h % 16)]).ToArray());
                if (FieldDimension(cols, p) != spans[a].GetInt32() ||
                    FieldDimension(pairs, p) != root.GetProperty("paired")[a].GetInt32() ||
                    FieldDimension(unfold, p) != root.GetProperty("residualRanks")[a].GetInt32())
                    throw new InvalidDataException("Field rank mismatch");
            }
        }
        if (errors != root.GetProperty("errors").GetInt32())
            throw new InvalidDataException("Field score mismatch");
        Console.WriteLine($"p={p} errors={errors}");
        if (errors != 0)
            return;
        var frame = PrimeFrame(Array.ConvertAll(f, x => (System.Numerics.BigInteger)x), p, p);
        foreach (var point in new[] { f, Array.ConvertAll(frame, x => Mod((long)x, p)) })
        {
            var exact = LiftField(point, p, out int depth, publish: Console.WriteLine);
            Console.WriteLine($"lift depth={depth}");
            if (exact == null)
                continue;
            var proof = LiveReconstruction.RationalCertificate(Array.ConvertAll(exact, v => (v, Scale)),
                "rank-47 finite field replay") ?? throw new InvalidDataException("Invalid rational lift");
            Console.WriteLine(proof);
            break;
        }
    }

    // Use a 4 by 4 or 7 by 9 basis followed by its sum. Any extra
    // columns use distinct coordinates outside the rectangle.
    private static int[] Planted(int axis, int n, int seed, bool all = false, int cancelPrime = 0)
    {
        int rows = all ? 7 : 4, cols = all ? 9 : 4;
        int[] f = new int[n * Width];
        int a = 16 * ((axis + 1) % 3), b = 16 * ((axis + 2) % 3);
        var slots = Enumerable.Range(0, n).ToArray();
        new Random(seed).Shuffle(slots);
        for (int i = 0; i < n; i++)
        {
            int t = slots[i] * Width;
            f[t + axis * 16 + i % 8] = f[t + axis * 16 + 8 + i / 8] = 1;
            if (cancelPrime != 0 && i <= rows * cols)
            {
                f[t + axis * 16 + i % 8] = f[t + axis * 16 + 8 + i / 8] = 0;
                f[t + axis * 16] = i == rows * cols ? cancelPrime - 1 : 1;
            }
            if (i == rows * cols)
            {
                for (int j = 0; j < rows; j++)
                    f[t + a + j] = 1;
                for (int j = 0; j < cols; j++)
                    f[t + b + j] = 1;
            }
            else
            {
                f[t + a + (i < rows * cols ? i / cols : 4 + (i - 17) / 16)] = 1;
                f[t + b + (i < rows * cols ? i % cols : (i - 17) % 16)] = 1;
            }
        }
        return f;
    }

    private static HashSet<string> Signature(int[] f) =>
        ShadowCharts(f, false).Last().Chunk(Width).Select(x => string.Join(',', x)).ToHashSet();

    public static void WideControl()
    {
        var launch = new Launch(1);
        int tests = 0;
        foreach (int p in new[] { 3, 5, 7, 11, 13 })
            for (int axis = 0; axis < 3; axis++)
                foreach (int n in new[] { 48, 64 })
                    for (int j = 0; j < 4; j++)
                    {
                        bool all = n == 64 && j == 3, cancel = j == 2;
                        int drops = cancel ? 17 : 1;
                        var f = Planted(axis, n, 47 + j, all, cancel ? p : 0);
                        launch.Run(f, p, 1, 0, (uint)axis);
                        var g = launch.Sample();
                        Require(launch.Metrics[axis + 1] == 1 && launch.Metrics[5] == (all ? 64 : 17) &&
                            launch.Metrics[4] == drops && g.Length == (n - drops) * Width, $"p={p} axis={axis} n={n} trial={j} metrics={string.Join(',', launch.Metrics)}");
                        EqualTensor(f, g, p);
                        tests++;
                    }
        Console.WriteLine($"GPU verified {tests} planted 17- and 64-column circuits");
    }

    public static void CoplanarControl(int trials)
    {
        if (trials < 1)
            throw new ArgumentOutOfRangeException(nameof(trials));
        var buf = new int[64 * 320];
        for (int axis = 0; axis < 3; axis++)
            foreach (int n in new[] { 48, 64 })
            {
                int[] f = Planted(axis, n, 47);
                var g = ShadowCollapse(f, axis, buf)!;
                Require(g.Length == (n - 1) * Width && FieldResidual(f, ShadowPrime).SequenceEqual(
                    FieldResidual(g, ShadowPrime)), "17-column circuit");
            }
        var source = ProjectShadow(Reconstruct(Load(DefaultSource))!, Scale);
        var basis = Signature(source);
        int overlaps = 0;
        int checkedSteps = 0, changed = 0, max = 0, exact = 0, certified = 0;
        var state = new LiveWalk();
        for (int trial = 0; trial < trials; trial++)
        {
            bool above = false;
            int[] previous = source;
            var touched = new HashSet<int>();
            state.ShadowWalk((int[])source.Clone(), new Random(47 + trial), buf, 64, f =>
            {
                checkedSteps++;
                if (f.Length > previous.Length)
                {
                    for (int i = 0; i < previous.Length; i += Width)
                        if (!previous.AsSpan(i, Width).SequenceEqual(f.AsSpan(i, Width)) && !touched.Add(i))
                            overlaps++;
                    touched.Add(previous.Length);
                }
                if (f.Length < previous.Length)
                    touched.Clear();
                previous = f.ToArray();
                Require(!FieldResidual(f, ShadowPrime).AsSpan().ContainsAnyExcept(0), "shadow identity");
                if (above && f.Length == 48 * Width)
                {
                    bool different = !basis.SetEquals(Signature(f));
                    if (different)
                        changed++;
                    if (RecoverShadow(f) != null || ShadowCertificate(f) != null)
                    {
                        certified++;
                        if (different)
                            exact++;
                    }
                }
                above = f.Length > 48 * Width;
                if (f.Length == 54 * Width)
                    max = Math.Max(max, basis.Except(Signature(f)).Count());
            });
        }
        var shortWalk = new LiveWalk();
        for (int trial = 0; trial < trials; trial++)
        {
            int step = 0, prior = source.Length;
            shortWalk.ShadowWalk((int[])source.Clone(), new Random(47 + trial), buf, 8, f =>
            {
                Require(f.Length <= 50 * Width && (step < 4 || f.Length <= prior), "short descent");
                Require(!FieldResidual(f, ShadowPrime).AsSpan().ContainsAnyExcept(0), "short identity");
                step++;
                prior = f.Length;
            });
        }
        Console.WriteLine($"short walks={trials} drops={shortWalk.ShadowDrops} returns={shortWalk.ShadowReturns}");
        Require(state.ShadowBridges >= trials && (trials < 10 || overlaps > 0), "overlapping excursions");
        Console.WriteLine($"walks={trials} verified={checkedSteps} bridges={state.ShadowBridges} " +
            $"shears={state.ShadowShears} drops={state.ShadowDrops} maxChanged={max} overlaps={overlaps} " +
            $"returns={state.ShadowReturns} certified={certified} different={changed} exactDifferent={exact} hits={state.ShadowHits}");
    }
}
