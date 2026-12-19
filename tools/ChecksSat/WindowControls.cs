using System.Diagnostics;
using System.Reflection;

internal static class WindowControls
{
    // Exercise the actual worker model with small synthetic targets without
    // giving the production protocol a way to override matrix multiplication.
    internal static void Run(string exe)
    {
        var assembly = Assembly.LoadFrom(Path.ChangeExtension(exe, ".dll"));
        BinaryControls.Run(assembly);
        var worker = assembly.GetType("LiveRepair", throwOnError: true)!;
        var window = worker.GetMethod("Window", BindingFlags.NonPublic | BindingFlags.Static)!;
        var solve = worker.GetMethod("Solve", BindingFlags.NonPublic | BindingFlags.Static)!;
        foreach (int p in new[] { 3, 5 })
        foreach (int mode in new[] { 0, 1, 2 })
        {
            // All products start with A0 B0 C0. Mode 1 adds A1 to every
            // product, so correcting cell 1 necessarily breaks cell 257.
            // Mode 2 keeps singleton supports, ruling out any support change.
            int[] x = new int[2256], d = new int[4096];
            for (int t = 0; t < x.Length; t += 48)
            {
                x[t] = x[t + 16] = x[t + 32] = 1;
                if (mode == 1) x[t + 1] = 1;
            }
            int focus = mode == 2 ? 0 : 1;
            d[focus] = 1;
            var patch = window.Invoke(null, [x, d, p, focus, new[] { focus }, 8, new Random(82), -1, true])!;
            if (mode == 1)
            {
                var editable = (bool[])patch.GetType().GetProperty("Editable")!.GetValue(patch)!;
                for (int i = 0; i < editable.Length; i++) editable[i] = i % 48 == 33;
            }
            int[]? y = (int[]?)solve.Invoke(null, [patch, 77, Stopwatch.StartNew(), 2000L, null, 1]);
            if (mode == 2)
            {
                if (y != null) throw new InvalidDataException("Accepted unchanged support");
                Console.WriteLine($"F{p} impossible support rejected");
                continue;
            }
            if (y == null || y.Chunk(16).Any(leg => leg.All(v => v == 0))) throw new InvalidDataException("No witness");
            int changed = x.Chunk(48).Zip(y.Chunk(48)).Count(pair =>
                pair.First.Zip(pair.Second).Any(v => (v.First == 0) != (v.Second == 0)));
            for (int u = 0; u < d.Length; u++)
            {
                for (int t = 0; t < x.Length; t += 48)
                {
                    int a = t + (u >> 8), b = t + 16 + (u >> 4 & 15), c = t + 32 + (u & 15);
                    d[u] += x[a] * x[b] * x[c] - y[a] * y[b] * y[c];
                }
                d[u] %= p;
            }
            int score = d.Count(v => v != 0);
            if (changed < 2 || d[focus] != 0 || score != mode || mode == 1 && d[257] == 0)
                throw new InvalidDataException("Invalid coordinated assignment");
            Console.WriteLine($"F{p} planted errors=1->{score} support changes in {changed} products");
        }
    }
}
