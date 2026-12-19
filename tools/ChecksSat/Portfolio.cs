using System.Diagnostics;
using System.Reflection;
using System.Text.Json;

internal static class Portfolio
{
    // Exercise the public pipe protocol with the same three independent
    // clients and per-request deadlines as the live scheduler.
    internal static void Batch(string path, int budget)
    {
        using var input = File.OpenRead(path);
        using var doc = JsonDocument.Parse(input);
        var live = doc.RootElement.GetProperty("Live");
        var nodes = live.GetProperty("Walk").GetProperty("Graph").GetProperty("Nodes");
        var pools = live.GetProperty("Defect").GetProperty("Pools");
        int[] Values(JsonElement e) => Array.ConvertAll(e.GetProperty("Factors").GetBytesFromBase64(), v => (int)v);
        int[][] binary = nodes.EnumerateArray().Select(Values).Where(x => x.Length == 2256).ToArray();
        Console.WriteLine("p,index,seed,before,after,variants,ms");
        using var start = new Barrier(3);
        var tasks = new[] { 2, 3, 5 }.Select(p => Task.Run(() =>
        {
            using var service = new LiveSatClient();
            var seen = new HashSet<string>();
            var archive = p == 2 ? binary : pools.EnumerateArray().Single(s => s.GetProperty("P").GetInt32() == p &&
                s.GetProperty("Rank").GetInt32() == 47).GetProperty("Archive").EnumerateArray().Select(Values).ToArray();
            int round = 0;
            foreach (int entry in new[] { 0, 8, 12, 13, 14, 15, 16, 17 })
            {
                int i = p == 2 ? round++ % binary.Length : entry;
                if (!start.SignalAndWait(TimeSpan.FromSeconds(15))) throw new TimeoutException("Client barrier");
                if (i >= archive.Length) continue;
                int seed = 4441 + entry * 17;
                int[] x = archive[i];
                int m = p == 2 ? 4 : p;
                int before = Audit.Check("live", x, m);
                var watch = Stopwatch.StartNew();
                var y = service.Repair(x, p, seed, budget);
                var extra = service.TakeBinaryVariants();
                long elapsed = watch.ElapsedMilliseconds;
                int after = Audit.Check("live", y, m);
                if (after > before || p == 2 && !x.SequenceEqual(y) && after != 0 || y.Any(v => (uint)v >= m))
                    throw new InvalidDataException("Bad portfolio result");
                foreach (var v in extra)
                    if (p != 2 || !seen.Add(string.Join(',', RankBinary.Pack(v).Order())) ||
                        !RankBinary.Exact(v, 4) || RankBinary.Liftable(v, 4, out _, out _))
                        throw new InvalidDataException("Bad or repeated variant");
                Console.WriteLine($"{p},{i},{seed},{before},{after},{extra.Length},{elapsed}");
            }
        })).ToArray();
        Task.WhenAll(tasks).GetAwaiter().GetResult();
    }

    // Reuse the identical mask, term set, seed and time allowance at every
    // worker count. Rotate order to distribute startup and thermal effects.
    internal static void Compare(string exe, string file, int budget, int repeats)
    {
        using var input = File.OpenRead(file);
        using var doc = JsonDocument.Parse(input);
        var live = doc.RootElement.GetProperty("Live");
        var assembly = Assembly.LoadFrom(Path.ChangeExtension(exe, ".dll"));
        MethodInfo Method(string type, string name) => assembly.GetType(type, true)!
            .GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static)!;
        var odd = Method("LiveRepair", "Solve");
        var binary = Method("BinaryWindow", "Solve");
        var select = Method("BinaryRepair", "Select");
        var window = Method("LiveRepair", "Window");
        int[] target = new int[4096];
        for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++)
            target[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;
        using var process = Process.GetCurrentProcess();
        int caseNumber = 0;
        Console.WriteLine("field,kind,index,seed,workers,status,before,after,wallMs,cpuMs");
        void Matched(int p, string kind, int index, int seed, int[] x, MethodInfo method, object?[] prefix)
        {
            int modulus = kind == "coupled" ? 4 : p;
            int before = Audit.Check("live", x, modulus);
            for (int i = 0; i < 3; i++)
            {
                int workers = 1 << ((caseNumber + i) % 3);
                var watch = new Stopwatch();
                object?[] args = [.. prefix, seed, watch, (long)budget, null, workers];
                if (p == 2) args = [.. args, null];
                var cpu = process.TotalProcessorTime;
                watch.Start();
                var y = (int[]?)method.Invoke(null, args);
                watch.Stop();
                long ms = (long)(process.TotalProcessorTime - cpu).TotalMilliseconds;
                int after = y == null ? before : Audit.Check("live", y, modulus);
                if (y != null && (y.Any(v => (uint)v >= modulus) || after > before || p == 2 && after != 0))
                    throw new InvalidDataException("Invalid portfolio assignment");
                Console.WriteLine($"{p},{kind},{index},{seed},{workers},{args[prefix.Length + 3]},{before},{after},{watch.ElapsedMilliseconds},{ms}");
            }
            caseNumber++;
        }

        int[] Values(JsonElement e) => Array.ConvertAll(e.GetProperty("Factors").GetBytesFromBase64(), v => (int)v);
        for (int rep = 0; rep < repeats; rep++)
        {
            int index = 0;
            foreach (var node in live.GetProperty("Walk").GetProperty("Graph").GetProperty("Nodes").EnumerateArray())
            {
                var x = Values(node);
                if (x.Length != 2256) continue;
                int seed = 8761 + 17 * index + 263 * rep;
                var cert = BinaryLift.Analyze(x, target).Certificate;
                if (cert.Length == 0) continue;
                var (terms, mask) = ((int[], bool[]))select.Invoke(null, [x, cert, Array.Empty<int>(), new Random(seed), 12])!;
                foreach (bool coupled in new[] { false, true })
                    Matched(2, coupled ? "coupled" : "projected", index, seed, x, binary, [x, target, terms, mask, cert, coupled]);
                index++;
            }
            foreach (var pool in live.GetProperty("Defect").GetProperty("Pools").EnumerateArray())
            {
                int p = pool.GetProperty("P").GetInt32();
                if (p is not (3 or 5) || pool.GetProperty("Rank").GetInt32() != 47) continue;
                var archive = pool.GetProperty("Archive");
                foreach (int id in new[] { 0, 8, 12, 13, 14, 15 })
                {
                    if (id >= archive.GetArrayLength()) continue;
                    var x = Values(archive[id]);
                    int seed = 4441 + id * 17 + rep * 263;
                    var d = (int[])Method("LiveRepair", "Residual").Invoke(null, [x, p])!;
                    int[] cells = Enumerable.Range(0, 4096).Where(i => d[i] != 0).ToArray();
                    if (cells.Length == 0) continue;
                    new Random(seed).Shuffle(cells);
                    int focus = cells[0], axis = seed % 3;
                    foreach (string kind in cells.Length == 1 ? new[] { "move", "exact" } : new[] { "slice", "full" })
                    {
                        int slice = kind == "slice" ? 16 * axis + (focus >> (8 - 4 * axis) & 15) : -1;
                        var patch = window.Invoke(null, [x, d, p, focus, cells, 8 + seed % 5, new Random(seed), slice, kind == "move"]);
                        Matched(p, kind, id, seed, x, odd, [patch]);
                    }
                }
            }
        }
    }
}
