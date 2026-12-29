using System.Diagnostics;
using System.Text.Json;

internal static partial class RankGpu
{
    private static int[] FlipPair(int[] f, int a, int b, int shared, int sign)
    {
        int x = 16 * ((shared + 1) % 3), y = 16 * ((shared + 2) % 3);
        int[] g = (int[])f.Clone();
        for (int j = 0; j < 16; j++)
        {
            g[a + x + j] += sign * f[b + x + j];
            g[b + y + j] -= sign * f[a + y + j];
        }
        return g;
    }

    private static int[]? MergePair(int[] f, bool allowFlip = true)
    {
        bool Same(int a, int b, int leg) => f.AsSpan(a + 16 * leg, 16).SequenceEqual(f.AsSpan(b + 16 * leg, 16));
        for (int a = 0; a < f.Length; a += Width)
            for (int b = a + Width; b < f.Length; b += Width)
                for (int l = 0; l < 3; l++)
                {
                    if (!Same(a, b, l) || !Same(a, b, (l + 1) % 3))
                        continue;
                    var g = f[..b].Concat(f[(b + Width)..]).ToArray();
                    int x = 16 * ((l + 2) % 3);
                    for (int i = 0; i < 16; i++)
                        g[a + x + i] += f[b + x + i];
                    if (HasProducts(g))
                        return g;
                }
        if (!allowFlip)
            return null;
        for (int a = 0; a < f.Length; a += Width)
            for (int b = 0; b < f.Length; b += Width)
                for (int l = 0; l < 3; l++)
                    if (a != b && Same(a, b, l))
                        foreach (int sign in new[] { 1, -1 })
                            if (MergePair(FlipPair(f, a, b, l, sign), false) is { } g)
                                return g;
        return null;
    }

    private static int[] ExpandControl(int[] f, Random rng, bool disguise)
    {
        int a = rng.Next(f.Length / Width) * Width, b = (a + Width) % f.Length;
        var g = f.Concat(f.AsSpan(a, Width).ToArray()).ToArray();
        for (int i = 0; i < 16; i++)
        {
            g[f.Length + i] = f[b + i];
            g[a + i] -= f[b + i];
        }
        if (disguise)
            g = FlipPair(g, f.Length, b, 0, rng.Next(2) * 2 - 1);
        if (!HasProducts(g))
            throw new InvalidDataException("Degenerate expansion");
        return g;
    }

    private static int[] ShuffleProducts(int[] f, Random rng)
    {
        int[] idx = Enumerable.Range(0, f.Length / Width).ToArray();
        rng.Shuffle(idx);
        return idx.SelectMany(t => f.AsSpan(t * Width, Width).ToArray()).ToArray();
    }

    internal static void DiscoveryBench(string[] args)
    {
        var source = Load(args.Length > 1 ? args[1] : DefaultSource);
        var rows = new List<object>();
        foreach (string test in new[] { "split49", "flip49", "expanded50", "hidden", "basis-hidden", "pursuit-hidden", "pursuit-basis-hidden", "adaptive-hidden", "adaptive-basis-hidden", "known" })
        {
            int recovered = 0, localized = 0;
            double gpuMs = 0;
            var timer = Stopwatch.StartNew();
            const int cases = 12;
            for (int i = 0; i < cases; i++)
            {
                var rng = new Random(47108 + i);
                var f = RepairControl(source, test is "hidden" or "pursuit-hidden" or "adaptive-hidden" ? 0 : 1 + 5 * i, out int d)!;
                if (test is "split49" or "flip49" or "expanded50")
                {
                    var expanded = ExpandControl(f, rng, test != "split49");
                    if (test == "expanded50")
                        expanded = ExpandControl(expanded, rng, false);
                    expanded = ShuffleProducts(expanded, rng);
                    if (VerifiedGrid(expanded, d) == null)
                        throw new InvalidDataException("Bad expansion");
                    while (expanded.Length > 48 * Width && MergePair(expanded) is { } reduced)
                        expanded = reduced;
                    if (expanded.Length == 48 * Width && VerifiedGrid(expanded, d) != null)
                        recovered++;
                    continue;
                }
                f = ShuffleProducts(f, rng);
                var order = Enumerable.Range(0, 48).ToArray();
                rng.Shuffle(order);
                int k = i % 2 == 0 ? 7 : 12;
                var damage = order[..k];
                foreach (int t in damage)
                    for (int leg = 0; leg < 3; leg++)
                    {
                        int pos = t * Width + leg * 16 + rng.Next(16);
                        int step = i < 6 ? 1 : d / 2;
                        f[pos] += f[pos] > 0 ? -step : step;
                    }
                int[] r = GridResidual(f, d);
                if (!HasProducts(f) || GridScore(r).Errors == 0)
                    throw new InvalidDataException("Bad damage");
                // Search receives only the corrupted factors and the tensor.
                var full = Array.ConvertAll(f, v => (double)v / d);
                int[] slots = test == "known" ? damage : test.StartsWith("pursuit") || test.StartsWith("adaptive") ? Pursue(full, 16) : ReleaseByGradient(full, [], 16);
                bool adaptive = test.StartsWith("adaptive");
                Progress? state = adaptive ? new Progress { GroupVisits = 1 } : null;
                var fit = FitLocal(f, d, slots, LocalTensor(f, r, slots), new Random(614 + i), 512, 24, state);
                gpuMs += fit.Milliseconds;
                if (adaptive && fit.Exact == null)
                {
                    slots = Pursue(full, 24);
                    fit = FitLocal(f, d, slots, LocalTensor(f, r, slots), new Random(721 + i), 256, 24, state);
                    gpuMs += fit.Milliseconds;
                }
                if (damage.All(slots.Contains))
                    localized++;
                if (fit.Exact != null && Exact(fit.Exact) && HasProducts(fit.Exact))
                    recovered++;
            }
            rows.Add(new
            {
                test,
                cases,
                recovered,
                localized = test.EndsWith("hidden") ? (int?)localized : null,
                gpuMs,
                elapsedMs = timer.Elapsed.TotalMilliseconds
            });
        }
        Console.WriteLine(JsonSerializer.Serialize(rows));
    }
}
