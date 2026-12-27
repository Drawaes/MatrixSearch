using System.Diagnostics;
using System.Text.Json;

// Link with src/**/*.cs in an isolated project, StartupObject=ChecksOrbits.
// Run from the repository root so the signed catalog and controls are available.
internal static class ChecksOrbits
{
    public static void Main(string[] args)
    {
        if (args.Length == 0) RankGpu.CheckModularOrbits();
        else if (args is ["--drops"]) RankGpu.CheckOrbitDrops();
        else if (args.Length == 3 && args[0] == "--lower")
            RankGpu.CheckLowerOrbits(args[1], int.Parse(args[2]));
        else if (args.Length == 3 && args[0] == "--signed")
            RankGpu.CheckSignedOrbits(args[1], int.Parse(args[2]));
        else throw new ArgumentException("Usage: ChecksOrbits [--drops | --lower output.json trials | --signed output.json trials]");
    }
}

internal static unsafe partial class RankGpu
{
    internal static void CheckModularOrbits() => LiveModularOrbit.CheckAll();

    private sealed partial class LiveModularOrbit
    {
        private static void Require(bool ok, string reason)
        {
            if (!ok) throw new InvalidDataException(reason);
        }

        // Replay E_ij E_kl in output coordinates, transposing the trace leg.
        private static int Replay(int[] f, int p)
        {
            int errors = 0;
            Span<int> product = stackalloc int[16];
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                {
                    product.Clear();
                    for (int t = 0; t < f.Length; t += 48)
                    {
                        int u = f[t + a] * f[t + 16 + b];
                        for (int k = 0; k < 16; k++) product[k] += u * f[t + 32 + k % 4 * 4 + k / 4];
                    }
                    if (a % 4 == b / 4) product[a / 4 * 4 + b % 4]--;
                    foreach (int x in product) if (x % p != 0) errors++;
                }
            return errors;
        }

        private static void Controls(string name, int p)
        {
            var field = new Field(name, p);
            var rng = new Random(p + 561);
            var work = new Workspace();
            using var catalog = JsonDocument.Parse(File.ReadAllBytes($"results/discovery-audit/Catalog/{name}.json"));
            int generator = 0;
            foreach (var entries in catalog.RootElement.GetProperty("generators").EnumerateArray())
            {
                generator++;
                foreach (var entry in entries.EnumerateArray())
                {
                    int row = entry[0].GetInt32(), col = entry[1].GetInt32(), sign = entry[2].GetInt32();
                    var image = field.Maps[0][col].AsSpan(48 * generator, 48);
                    Require(image[row] == Mod(sign, p) && image.Count(0) == 47, "Generator mismatch");
                }
            }
            var types = catalog.RootElement.GetProperty("types");
            Require(types.GetArrayLength() == field.Types.Length, "Missing sectors");
            for (int id = 0; id < field.Types.Length; id++)
            {
                var o = field.Types[id];
                Require(types[id].GetProperty("Signs").Deserialize<int[]>()!.SequenceEqual(o.Signs) &&
                    types[id].GetProperty("Reps").Deserialize<int[]>()!.SequenceEqual(o.Reps), "Sector metadata");
                for (int i = 0; i < 20; i++) field.Check(field.Draw(id, rng));
            }
            string path = $"results/discovery-audit/ModularCatalog/square-{name}-{p}-49.json";
            var truth = JsonSerializer.Deserialize<Snapshot>(File.ReadAllBytes(path))!.Blocks;
            var search = new Search(field, [.. truth], rng, work);
            search.Start();
            Require(Replay(search.Verify(49), p) == 0, "Square");
            for (int i = 0; i < truth.Length; i++) search.B[i] = truth[i] with { Weight = rng.Next(2, p) };
            search.Start();
            Require(search.Errors > 0, "Weights undamaged");
            search.Solve();
            Require(Replay(search.Verify(49), p) == 0, "Weight repair");

            int slot = Array.FindIndex(truth, b => b.Id == 0);
            var original = truth[slot];
            int column = rng.Next(16);
            int[] damaged = original.Factors.Select((x, i) => (x + 2 * field.Maps[0][column][i]) % p).ToArray();
            void Damage()
            {
                truth.CopyTo(search.B, 0);
                search.B[slot] = original with { Factors = damaged };
                search.Start();
                Require(Replay(search.Verify(49), p) > 0, "Undamaged coordinate");
            }
            Damage();
            search.Move(slot, column, true);
            Require(Replay(search.Verify(49), p) == 0, "Coordinate repair");
            Damage();
            for (int i = 0; i < 256 && search.Errors != 0; i++) search.Batch();
            Require(Replay(search.Verify(49), p) == 0 && search.BatchWins > 0, "Joint factor repair");

            // Force a shared leg with different amplitudes and proportional representatives.
            int[] a = Enumerable.Range(0, 48).Select(_ => rng.Next(p)).ToArray();
            int[] b = Enumerable.Range(0, 48).Select(_ => rng.Next(p)).ToArray();
            for (int i = 0; i < 16; i++) b[i] = 2 * a[i] % p;
            var pair = new Search(field, [new(0, field.Images(field.Types[0], a), 3),
                new(0, field.Images(field.Types[0], b), 2)], rng, work);
            pair.Start();
            int terms = 2 * field.Types[0].Size;
            pair.Verify(terms);
            for (int trial = 0; trial < 12 && pair.Flips == 0; trial++) pair.Flip();
            Require(pair.Flips > 0, "Missing flip");
            pair.Verify(terms);
            pair.B[0].Factors[48] = (pair.B[0].Factors[48] + 1) % p;
            try { pair.Verify(terms); }
            catch (InvalidDataException) { return; }
            throw new InvalidDataException("Accepted corrupt coset");
        }

        // Remove product order and leg scaling when measuring seed variety.
        private static string ProductKey(int[] f, int p)
        {
            var terms = new List<string>();
            Span<byte> term = stackalloc byte[49];
            for (int t = 0; t < f.Length; t += 48)
            {
                int weight = 1;
                for (int j = 0; j < 48; j += 16)
                {
                    var row = f.AsSpan(t + j, 16);
                    int pivot = row[row.IndexOfAnyExcept(0)];
                    int inv = Reciprocal(pivot, p);
                    weight = weight * pivot % p;
                    for (int i = 0; i < 16; i++) term[j + i] = (byte)(row[i] * inv % p);
                }
                term[48] = (byte)weight;
                terms.Add(Convert.ToBase64String(term));
            }
            terms.Sort(StringComparer.Ordinal);
            return p + "/" + string.Concat(terms);
        }

        internal static void CheckAll()
        {
            using var state = JsonSerializer.Deserialize<LiveState>("""{"FirstRound":17,"Seeded":true}""")!;
            var live = state.Modular;
            Require(live.Lanes.Count == 0, "Old checkpoint defaults");
            var defect = state.Defect;
            var times = new List<double>();
            var unique = new HashSet<string>();
            var products = new HashSet<string>();
            var catalog = new HashSet<string>();
            foreach (string path in Directory.EnumerateFiles("results/discovery-audit/ModularCatalog", "*.json"))
            {
                var s = JsonSerializer.Deserialize<Snapshot>(File.ReadAllBytes(path))!;
                if (s.P is not (5 or 101) || s.Rank is not (46 or 47) || s.Fifth) continue;
                int[] x = s.Blocks.SelectMany(b => b.Factors.Select((x, i) =>
                    i % 48 < 16 ? x * b.Weight % s.P : x)).ToArray();
                if (HasProducts(x)) catalog.Add(ProductKey(x, s.P));
            }
            int freshBest = 4097, improved = 0;
            for (int round = 0; round < 40; round++)
                foreach (int rank in new[] { 46, 47 })
                    foreach (int p in new[] { 5, 101 })
                    {
                        var start = Stopwatch.GetTimestamp();
                        int[] f = live.Step(rank, p, rank * 100000 + p * 100 + round);
                        times.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                        var lane = live.Lanes.Single(l => l.P == p && l.Rank == rank && l.Name == Actions[round % Actions.Length]);
                        Require(f.Length == rank * 48 && f.All(x => x >= 0 && x < p) && HasProducts(f), "Output");
                        Require(lane.Steps == round / Actions.Length + 1 && lane.LastErrors == Replay(f, p) &&
                            lane.LastErrors <= lane.InitialErrors && lane.BestErrors <= lane.LastErrors, "Score");
                        if (lane.Steps is 3 or 5 or 7) freshBest = Math.Min(freshBest, lane.LastErrors);
                        if (lane.LastErrors < lane.InitialErrors) improved++;
                        defect.Seed(f, p);
                        products.Add(ProductKey(f, p));
                        unique.Add(Convert.ToBase64String(Array.ConvertAll(f, v => (byte)v)));
                        if (round % 4 == 2)
                        {
                            string json = JsonSerializer.Serialize(live);
                            state.Modular = live = JsonSerializer.Deserialize<LiveModularOrbit>(json)!;
                            Require(JsonSerializer.Serialize(live) == json, "Checkpoint round trip");
                        }
                    }
            Require(live.Lanes.Count == 20 && unique.Count >= 100, "Coverage");
            int varied = products.Except(catalog).Count();
            Require(varied > 40, "Repeated catalog seeds");
            Require(live.Lanes.Sum(l => l.Cuts) == 14, "Whole-orbit cuts");
            using var copy = state.Freeze();
            Require(copy.FirstRound == 17 && copy.Seeded && JsonSerializer.Serialize(copy.Modular) ==
                JsonSerializer.Serialize(live), "Live checkpoint");
            Require(copy.Defect.Pools.Sum(pool => pool.Pending.Count) >= unique.Count, "Defect import");
            Require(!JsonSerializer.Serialize(live.Summary()).Contains("Factors"), "Large summary");
            Console.WriteLine($"steps {times.Count}, improved {improved}, distinct {unique.Count}, fresh minimum {freshBest}, checkpoint {JsonSerializer.SerializeToUtf8Bytes(live).Length} bytes");
            Console.WriteLine($"distinct product multisets {products.Count}, absent from catalog {varied}");
            Console.WriteLine($"cold {times[0]:F2} ms, warm median {times.Skip(1).Order().ElementAt(79):F2}, p95 {times.Skip(1).Order().ElementAt(151):F2}, max {times.Skip(1).Max():F2}");
            Console.WriteLine($"scored {live.Lanes.Sum(l => l.Tested)}, flipped {live.Lanes.Sum(l => l.Flips)}, joint weights {live.Lanes.Sum(l => l.Joint)}/{live.Lanes.Sum(l => l.Solves)}, joint factors {live.Lanes.Sum(l => l.BatchWins)}/{live.Lanes.Sum(l => l.Batches)}");
            foreach (var lane in live.Lanes) Console.WriteLine($"{lane.Name} {lane.Rank} mod {lane.P} best {lane.BestErrors}");
            foreach (string name in Actions)
                foreach (int p in new[] { 5, 101 })
                {
                    Controls(name, p);
                    Console.WriteLine($"{name} mod {p} passed");
                }
        }
    }
}
