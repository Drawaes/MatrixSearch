using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length is not (2 or 3)) throw new ArgumentException("verify directory | directory starts rounds | refine directory rounds");
var groups = Group.All().ToArray();
string cache = Path.Combine(AppContext.BaseDirectory, "catalog");
Directory.CreateDirectory(cache);
foreach (var g in groups) g.Catalog(cache);
if (args[0] == "refine")
{
    Search.Refine(groups, args[1], int.Parse(args[2]));
    return;
}
if (args[0] == "verify")
{
    int total = 0, hits = 0;
    using var profile = args.Length == 3 ? File.CreateText(args[2]) : null;
    profile?.WriteLine("file,group,p,rank,basis,errors,left,right,output");
    foreach (string path in Directory.EnumerateFiles(args[1], "*.json").Order(StringComparer.Ordinal))
    {
        var s = JsonSerializer.Deserialize<Snapshot>(File.ReadAllText(path))!;
        var g = groups.Single(g => g.Name == s.Name);
        if (g.Check(s.Blocks, s.Rank, s.P, basis: s.Fifth ? new Coordinates(s.P) : null) != s.Errors)
            throw new Exception(path);
        int[] ranks = Replay.Profile(s);
        profile?.WriteLine($"{Path.GetFileName(path)},{s.Name},{s.P},{s.Rank},{(s.Fifth ? "fifth" : "native")},{s.Errors},{string.Join(',', ranks)}");
        total++;
        if (s.Errors == 0 && s.Rank < 49)
            hits++;
    }
    Console.WriteLine($"Checked {total} files, {hits} exact files below 49.");
    if (total == 0)
        throw new Exception("No checkpoints");
    return;
}

string output = args[0];
int starts = int.Parse(args[1]), rounds = int.Parse(args[2]);
if (starts <= 0 || rounds <= 0) throw new ArgumentOutOfRangeException(nameof(args));
Directory.CreateDirectory(output);
string catalog = "results/discovery-audit/Catalog";
var clock = Stopwatch.StartNew();
var parallel = new ParallelOptions { MaxDegreeOfParallelism = 2 };
using var csv = File.CreateText(Path.Combine(output, "runs.csv"));
using var controls = File.CreateText(Path.Combine(output, "controls.csv"));
csv.WriteLine("group,p,rank,source,seed,layout,initial,final,tested,moves,rewriteMoves,solves,joint,ms,types,basis");
controls.WriteLine("group,p,rank,source,initial,final,tested,solves,basis");
foreach (var g in groups)
{
    var results = new List<Row>();
    foreach (int p in new[] { 5, 7, 11, 101 })
        foreach (bool fifth in new[] { false, true })
        {
            if (g.Order % p == 0)
                continue;
            if (fifth && (g.Order % 5 != 0 || p % 5 != 1))
                continue;
            string basis = fifth ? "fifth" : "native";
            var f = new Field(g, p, fifth ? new Coordinates(p) : null);
            string anchorPath = Path.Combine(catalog, $"anchor-{g.Name}.json");
            Block[]? anchor = null;
            if (File.Exists(anchorPath))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(anchorPath));
                var ids = doc.RootElement.GetProperty("Ids").Deserialize<int[]>()!;
                var factors = doc.RootElement.GetProperty("Factors").Deserialize<int[]>()!;
                int offset = 0;
                anchor = ids.Select(id =>
                {
                    var b = new Block(id, factors[offset..(offset + 48 * g.Types[id].Size)].Select(x => (x + p) % p).ToArray(), 1);
                    offset += b.Factors.Length;
                    return b;
                }).ToArray();
                Control(anchor, 49, Group.Target, "square");
            }
            void Save(string prefix, int rank, int errors, Block[] b)
            {
                var s = new Snapshot(g.Name, p, rank, errors, fifth, b);
                File.WriteAllText(Path.Combine(output, $"{prefix}-{g.Name}-{p}-{rank}{(fifth ? "-fifth" : "")}.json"), JsonSerializer.Serialize(s));
            }
            void Control(Block[] truth, int rank, int[]? target, string source)
            {
                var rng = new Random(rank * 100 + p);
                var search = new Search(f, [.. truth], rng);
                target ??= search.Product();
                int[]? plant = source == "square" ? null : target;
                search.Start(target);
                search.Verify(plant);
                if (search.Errors != 0)
                    throw new Exception("Control seed");
                for (int i = 0; i < truth.Length; i++)
                    search.B[i] = truth[i] with { Weight = rng.Next(2, p) };
                search.Start(target);
                int initial = search.Errors;
                search.Verify(plant);
                search.Solve();
                search.Verify(plant);
                if (initial == 0 || search.Errors != 0)
                    throw new Exception("Weight recovery");
                controls.WriteLine($"{g.Name},{p},{rank},{source}-weights,{initial},0,0,1,{basis}");
                // Corrupt one unknown coordinate of a free orbit. Scan every
                // coordinate of that orbit with no knowledge of the correction.
                truth.CopyTo(search.B, 0);
                int j = Array.FindIndex(truth, b => b.Id == 0);
                for (int tries = 0; tries < 100; tries++)
                {
                    int[] col = f.Maps[0][rng.Next(48)];
                    int k = rng.Next(1, p);
                    int[] v = truth[j].Factors.Select((x, i) => (x + k * col[i]) % p).ToArray();
                    if (!f.Valid(v))
                        continue;
                    search.B[j] = new(0, v, 1);
                    search.Start(target);
                    if (search.Errors > 0)
                        break;
                }
                initial = search.Errors;
                search.Verify(plant);
                int[] order = Enumerable.Range(0, 48).ToArray();
                rng.Shuffle(order);
                foreach (int i in order)
                {
                    if (search.Errors == 0)
                        break;
                    // Test each line through the same damaged point.
                    var bad = search.B[j];
                    search.Move(j, i, true);
                    if (search.Errors != 0)
                    {
                        search.B[j] = bad;
                        search.Start(target);
                    }
                }
                search.Verify(plant);
                if (initial == 0 || search.Errors != 0)
                    throw new Exception("Coordinate recovery");
                controls.WriteLine($"{g.Name},{p},{rank},{source}-line,{initial},0,{search.Tested},0,{basis}");
                if (plant == null)
                    Save("square", rank, 0, search.B);
            }
            foreach (int rank in new[] { 46, 47 })
            {
                int seed = Array.IndexOf(groups, g) * 10000000 + p * 10000 + rank * 100;
                var rng = new Random(seed);
                using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(catalog, $"best-{g.Name}-{rank}.json")));
                int[] bestIds = doc.RootElement.GetProperty("Ids").Deserialize<int[]>()!;
                int layout = doc.RootElement.GetProperty("Layout").GetInt32();
                int[] Pick(int l, int key)
                {
                    var random = new Random(key);
                    return g.Layouts[rank][l].SelectMany((n, i) =>
                    {
                        var types = g.Types.Where(o => o.Size == g.Sizes[i]).ToArray();
                        return Enumerable.Range(0, n).Select(_ => types[random.Next(types.Length)].Id);
                    }).ToArray();
                }
                Control(Pick(0, seed).Select(id => f.Draw(id, rng)).ToArray(), rank, null, "plant");
                var jobs = new List<(string source, int key, int layout, int[] ids, Block[]? init)>();
                for (int i = 0; i < starts; i++)
                {
                    int key = seed * 10 + i;
                    int l = i == 0 ? layout : i % 2 == 1 ? 0 : rng.Next(g.Layouts[rank].Count);
                    jobs.Add((i == 0 ? "catalog" : "fresh", key, l, i == 0 ? bestIds : Pick(l, key), null));
                }
                if (anchor != null)
                {
                    var drop = new HashSet<int>();
                    void Cuts(int start, int left)
                    {
                        if (left == 0)
                        {
                            var init = anchor.Where((_, i) => !drop.Contains(i)).ToArray();
                            jobs.Add(("cut", seed * 10 + jobs.Count, -1, init.Select(b => b.Id).ToArray(), init));
                            return;
                        }
                        for (int i = start; i < anchor.Length; i++)
                        {
                            int n = anchor[i].Factors.Length / 48;
                            if (n > left)
                                continue;
                            drop.Add(i);
                            Cuts(i + 1, left - n);
                            drop.Remove(i);
                        }
                    }
                    Cuts(0, 49 - rank);
                }
                var rows = new Row[jobs.Count];
                Parallel.For(0, jobs.Count, parallel, i =>
                {
                    var (source, key, l, ids, init) = jobs[i];
                    var watch = Stopwatch.StartNew();
                    var r = new Random(key);
                    var search = new Search(f, init ?? ids.Select(id => f.Draw(id, r)).ToArray(), r);
                    if (search.B.Sum(b => b.Factors.Length) != rank * 48)
                        throw new Exception("Rank");
                    search.Start(Group.Target);
                    int initial = search.Errors;
                    search.Verify();
                    search.Run(rounds);
                    search.Verify();
                    if (search.Errors == 0)
                    {
                        Save($"hit-{key}", rank, 0, search.B);
                        Console.WriteLine($"HIT {g.Name} {p} {rank} {key}");
                    }
                    string line = $"{g.Name},{p},{rank},{source},{key},{l},{initial},{search.Errors},{search.Tested},{search.Moves},{search.Rewrites},{search.Solves},{search.Joint},{watch.Elapsed.TotalMilliseconds:F3},{string.Join('/', ids)}";
                    rows[i] = new(source, initial, search.Errors, line + "," + basis, search.B);
                });
                foreach (var row in rows)
                {
                    csv.WriteLine(row.Line);
                    results.Add(row);
                }
                foreach (var arm in rows.GroupBy(row => row.Source == "cut" ? "cut" : "best"))
                {
                    var best = arm.MinBy(r => r.Final)!;
                    Save(arm.Key, rank, best.Final, best.B);
                }
                csv.Flush();
                controls.Flush();
            }
        }
    Console.WriteLine($"{g.Name}: {results.Count} min {results.Min(r => r.Final)}, elapsed {clock.Elapsed.TotalSeconds:F2}s");
}
File.WriteAllText(Path.Combine(output, "timing.txt"), $"{starts} starts, {rounds} rounds, 2 workers, {clock.Elapsed.TotalSeconds:F3} s including controls, excluding catalog generation{Environment.NewLine}");

internal sealed record Row(string Source, int Initial, int Final, string Line, Block[] B);
