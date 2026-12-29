using System.Security.Cryptography;
using System.Text.Json;

internal static partial class RankGpu
{
    private static string Previous(string path) => Path.ChangeExtension(path, "previous.json");

    internal static Checkpoint LoadCheckpoint(string path, out bool fallback)
    {
        static Checkpoint Read(string file)
        {
            using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            var c = JsonSerializer.Deserialize<Checkpoint>(stream);
            if (c?.Options?.Ranks == null || c.Elites == null || c.Rounds < 0 || c.Elites.Length != c.Options.Ranks.Length ||
                c.Elites.Where((entries, i) => entries == null || entries.Any(x => x != null &&
                    (x.Factors == null || !ValidCandidate(x, c.Options.Ranks[i])))).Any())
                throw new InvalidDataException("Damaged checkpoint header or population");
            return c;
        }
        fallback = false;
        try
        { return Read(path); }
        catch (Exception e) when ((e is JsonException or FileNotFoundException or InvalidDataException) && File.Exists(Previous(path)))
        {
            var saved = Read(Previous(path));
            // Preserve the damaged file. Never rotate it over the usable backup.
            if (File.Exists(path))
                File.Move(path, path + "." + Guid.NewGuid().ToString("N") + ".damaged");
            Program.SaveCheckpoint(path, saved);
            fallback = true;
            Console.WriteLine($"Recovered checkpoint round {saved.Rounds} after {e.GetType().Name}");
            return saved;
        }
    }

    // Per-category snapshots are committed separately from the large population
    // file. The index identity prevents borrowing records from unrelated runs.
    private sealed class RecordStore(string directory, string run, int seed)
    {
        private sealed record Envelope(string Run, int Seed, int Round, string Category, string Hash, byte[] Payload);
        private sealed record Winners(Candidate[] Top, Candidate[] Bounded, double[] Peaks, double[] BoundedPeaks);
        private sealed record Modular(int Prime, int Errors, int[] Values);
        private readonly Dictionary<int, Winners> cache = [];
        private readonly Dictionary<string, object> saved = [];
        private readonly string root = Path.Combine(directory, "records");
        internal int Restored, Discarded, Writes;
        internal object Summary() => new { Restored, Discarded, Writes };
        private void Write<T>(string category, int round, T value) where T : class
        {
            if (ReferenceEquals(saved.GetValueOrDefault(category), value))
                return;
            byte[] data = JsonSerializer.SerializeToUtf8Bytes(value);
            var row = new Envelope(run, seed, round, category, Convert.ToHexString(SHA256.HashData(data)), data);
            string path = Path.Combine(root, category + ".json");
            Program.Save(path, row, Previous(path));
            saved[category] = value;
            Writes++;
        }

        private T? Read<T>(string category) where T : class
        {
            string path = Path.Combine(root, category + ".json");
            foreach (string file in new[] { path, Previous(path) })
            {
                if (!File.Exists(file))
                    continue;
                try
                {
                    var row = JsonSerializer.Deserialize<Envelope>(File.ReadAllBytes(file));
                    if (row?.Run != run || row.Seed != seed || row.Category != category || row.Payload == null ||
                       row.Hash != Convert.ToHexString(SHA256.HashData(row.Payload)))
                        throw new InvalidDataException("Record checksum or scope mismatch");
                    var data = JsonSerializer.Deserialize<T>(row.Payload) ?? throw new InvalidDataException("Empty record");
                    saved[category] = data;
                    return data;
                }
                catch (Exception e) when (e is JsonException or InvalidDataException) { Discarded++; }
            }
            return null;
        }

        private static Candidate[] Top(IEnumerable<Candidate> items) =>
            items.OrderBy(x => x.Loss).DistinctBy(c => Fingerprint(c.Factors)).Take(3).ToArray();

        internal void CaptureRank(int rank, int round, Candidate[] population, Progress h)
        {
            if (population.Length > 0)
            {
                var last = cache.GetValueOrDefault(rank);
                var next = Top((last?.Top ?? []).Concat(population));
                var bounded = Top((last?.Bounded ?? []).Concat(population.Where(c => FitsScale(c.Factors))));
                if (last == null || !last.Top.SequenceEqual(next) || !last.Bounded.SequenceEqual(bounded))
                {
                    var winners = new Winners(next, bounded, next.Select(c => PeakTermNorm(c.Factors)).ToArray(),
                        bounded.Select(c => PeakTermNorm(c.Factors)).ToArray());
                    Write($"r{rank}", round, winners);
                    cache[rank] = winners;
                }
            }
            foreach (var f in h.Fields)
            {
                string key = $"r{rank}-p{f.Modulus}";
                if (f.Best != null && (saved.GetValueOrDefault(key) is not Modular prior || prior.Errors > f.Errors))
                    Write(key, round, new Modular(f.Modulus, f.Errors, f.Best));
            }
            foreach (var fit in h.SymmetricFits)
                Write($"r{rank}-action-{fit.Plan}", round, fit);
            foreach (var w in h.OrbitFields)
                if (w.Best != null)
                    Write($"modular-{w.Plan}-{w.Prime}-r{w.Minimum}", round, w.Best);
        }

        internal Candidate[] Recover(int rank, Candidate[] population, Progress h)
        {
            if (Read<Winners>($"r{rank}") is { } old)
            {
                var entries = old.Top.Concat(old.Bounded).ToArray();
                if (entries.All(c => ValidCandidate(c, rank)))
                {
                    cache[rank] = old;
                    double loss = population.FirstOrDefault()?.Loss ?? double.PositiveInfinity;
                    double bound = population.FirstOrDefault(x => FitsScale(x.Factors))?.Loss ?? double.PositiveInfinity;
                    if (entries.Any(x => x.Loss < loss || FitsScale(x.Factors) && x.Loss < bound))
                    {
                        population = SelectPopulation(population.Concat(entries));
                        Restored++;
                    }
                }
                else
                    Discarded++;
            }
            foreach (var f in h.Fields)
            {
                var oldField = Read<Modular>($"r{rank}-p{f.Modulus}");
                if (oldField == null || oldField.Errors >= f.Errors)
                    continue;
                if (oldField.Prime != f.Modulus || oldField.Values.Length != rank * Width || !HasProducts(oldField.Values) ||
                    CountFieldErrors(oldField.Values, f.Modulus) != oldField.Errors)
                {
                    Discarded++;
                    continue;
                }
                KeepField(f, oldField.Values, oldField.Errors);
                Restored++;
            }
            if (rank is 46 or 47)
                foreach (var plan in OrbitPlans.Value.Where(x => x.Target == rank))
                {
                    var fit = Read<OrbitFits>($"r{rank}-action-{plan.Id}");
                    if (fit == null || fit.Batches <= (h.SymmetricFits.FirstOrDefault(f => f.Plan == plan.Id)?.Batches ?? 0))
                        continue;
                    ValidateOrbitFits(new() { SymmetricFits = [fit] }, rank);
                    h.SymmetricFits = [.. h.SymmetricFits.Where(f => f.Plan != plan.Id), fit];
                    Restored++;
                }
            h.SymmetricVisits = h.SymmetricFits.Sum(x => x.Batches);
            return population;
        }
    }

    private static void TestRecordRecovery()
    {
        string dir = Path.Combine("results/rank-orbit-calibration", "archive-" + Guid.NewGuid().ToString("N"));
        var h = new Progress();
        var f = RecursiveSeed[..(47 * Width)];
        Candidate first = new(47, 2, 0, 0, 0, "deletion", Loss(f), f);
        var archive = new RecordStore(dir, "test", 7341);
        archive.CaptureRank(47, 2, [first], h);
        var broken = (double[])f.Clone();
        broken[0] += 10;
        Candidate other = first with { Factors = broken, Loss = Loss(broken), Round = 3 };
        archive.CaptureRank(47, 3, [first, other], h);
        string path = Path.Combine(dir, "records", "r47.json");
        File.WriteAllText(path + ".tmp", "{");
        var restart = new RecordStore(dir, "test", 7341);
        if (restart.Recover(47, [other], h)[0].Loss != first.Loss || restart.Restored != 1)
            throw new InvalidOperationException("Did not recover latest leader");
        File.WriteAllText(path, "{}");
        restart = new RecordStore(dir, "test", 7341);
        if (restart.Recover(47, [other], h)[0].Loss != first.Loss || restart.Discarded != 1)
            throw new InvalidOperationException("Previous archive generation missing");
        if (new RecordStore(dir, "unrelated", 7341).Recover(47, [other], h)[0] != other)
            throw new InvalidOperationException("Cross-run record injection");
        Console.WriteLine("Record recovery passed interrupted, damaged and unrelated archive tests.");
    }
}
