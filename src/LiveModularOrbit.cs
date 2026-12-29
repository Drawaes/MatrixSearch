using System.Diagnostics;
using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveModularOrbit
    {
        // Keep the amplitude outside the unweighted coset images, including
        // for stabilizers that permute all three legs.
        public sealed record Block(int Id, int[] Factors, int Weight);
        internal sealed record Snapshot(string Name, int P, int Rank, int Errors, bool Fifth, Block[] Blocks);

        public sealed class Lane
        {
            public int Rank { get; init; }
            public int P { get; init; }
            public string Name { get; init; } = "";
            public long Steps { get; set; }
            public long Tested { get; set; }
            public long Moves { get; set; }
            public long Rewrites { get; set; }
            public long Flips { get; set; }
            public long Cuts { get; set; }
            public long Solves { get; set; }
            public long Joint { get; set; }
            public long ExactDrops { get; set; }
            public long Batches { get; set; }
            public long BatchWins { get; set; }
            public double Ms { get; set; }
            public int InitialErrors { get; set; }
            public int LastErrors { get; set; }
            public int BestErrors { get; set; } = 4097;
            public Block[] Leader { get; set; } = [];

            internal Lane Clone() => new()
            {
                Rank = Rank,
                P = P,
                Name = Name,
                Steps = Steps,
                Tested = Tested,
                Moves = Moves,
                Rewrites = Rewrites,
                Flips = Flips,
                Cuts = Cuts,
                Solves = Solves,
                Joint = Joint,
                ExactDrops = ExactDrops,
                Batches = Batches,
                BatchWins = BatchWins,
                Ms = Ms,
                InitialErrors = InitialErrors,
                LastErrors = LastErrors,
                BestErrors = BestErrors,
                Leader = [.. Leader],
            };
        }

        internal static readonly string[] Actions = ["Split", "Skew", "Cycle", "SkewS3", "SplitS3"];
        private readonly Dictionary<(string, int), Field> fields = [];
        private Workspace? workspace, fractionalWorkspace;
        public List<Lane> Fractional { get; set; } = [];

        public List<Lane> Lanes { get; set; } = [];

        public LiveModularOrbit() { }

        internal LiveModularOrbit ShallowSnapshot() => new()
        {
            Lanes = Lanes.Select(l => l.Clone()).ToList(),
            Fractional = Fractional.Select(l => l.Clone()).ToList(),
        };

        public object Summary() => Lanes.Concat(Fractional).Where(s => s.Steps != 0).Select(s => new
        {
            s.Rank,
            s.P,
            s.Name,
            s.Steps,
            s.Ms,
            s.Tested,
            s.Moves,
            s.Rewrites,
            s.Flips,
            s.Cuts,
            s.Solves,
            s.Joint,
            s.ExactDrops,
            s.Batches,
            s.BatchWins,
            s.InitialErrors,
            s.LastErrors,
            s.BestErrors
        }).ToArray();

        public int[] Step(int rank, int p, int seed)
        {
            if (rank is < 40 or > 47)
                throw new ArgumentOutOfRangeException(nameof(rank));
            if (p is not (5 or 7 or 11 or 13 or 101))
                throw new ArgumentOutOfRangeException(nameof(p));
            long start = Stopwatch.GetTimestamp();
            if (!Lanes.Any(s => s.Rank == rank && s.P == p))
                foreach (string name in Actions)
                    Lanes.Add(new() { Rank = rank, P = p, Name = name });
            var lane = Lanes.Where(s => s.Rank == rank && s.P == p).MinBy(s => s.Steps)!;
            var key = (lane.Name, p);
            if (!fields.TryGetValue(key, out var field))
                fields[key] = field = new(lane.Name, p);
            var rng = new Random(seed);
            workspace ??= new();
            var blocks = StartBlocks(field, lane, rng, workspace);
            return RunLane(lane, field, blocks, rng, workspace, start);
        }

        // These free layouts require a factor of 2 or 3 in some
        // denominator over Q. Use only fields where it is invertible.
        internal (int P, int[] X) FractionalStep(long turn, int seed)
        {
            long start = Stopwatch.GetTimestamp();
            var (name, r, den) = (turn % 4) switch
            {
                0 => ("Cycle", 45, 3),
                1 => ("A4", 45, 3),
                2 => ("SkewS3", 42, 3),
                _ => ("H8", 40, 2)
            };
            int p = (turn / 4 % 3) switch { 0 => 7, 1 => 11, _ => 13 };
            var lane = Fractional.Find(l => l.Name == name && l.P == p);
            if (lane == null)
                Fractional.Add(lane = new() { Name = name, Rank = r, P = p });
            if (!fields.TryGetValue((name, p), out var field))
                fields[(name, p)] = field = SignedField(name, p, Library.Value);
            var rng = new Random(seed);
            int[] ids = name == "A4" ? [0, 0, 0, 1, 1, 1] : new int[r / field.Types[0].Size];
            var blocks = lane.Steps % 2 == 1 && lane.Leader.Length > 0 ? lane.Leader.ToArray() :
                ids.Select(i => field.Draw(i, rng) with { Weight = Reciprocal(den, p) }).ToArray();
            fractionalWorkspace ??= new(15);
            return (p, RunLane(lane, field, blocks, rng, fractionalWorkspace, start));
        }

        private static int[] RunLane(Lane lane, Field field, Block[] blocks, Random rng, Workspace work, long start)
        {
            int rank = lane.Rank;
            var search = new Search(field, blocks, rng, work);
            search.Start();
            lane.InitialErrors = search.Errors;
            search.Run(start);
            int[] values = search.Verify(rank);
            // The caller sends a shorter exact result to Lift at its actual
            // length. It must never replace the fixed-layout restart state.
            if (values.Length < rank * 48)
                lane.ExactDrops++;
            else if (search.Errors <= lane.BestErrors)
            {
                lane.Leader = blocks;
                lane.BestErrors = search.Errors;
            }
            lane.LastErrors = search.Errors;
            lane.Steps++;
            lane.Tested += search.Tested;
            lane.Moves += search.Moves;
            lane.Rewrites += search.Rewrites;
            lane.Flips += search.Flips;
            lane.Solves += search.Solves;
            lane.Joint += search.Joint;
            lane.Batches += search.Batches;
            lane.BatchWins += search.BatchWins;
            lane.Ms += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            return values;
        }

        private static Snapshot? Read(Lane lane, string prefix, int rank)
        {
            string path = $"results/discovery-audit/ModularCatalog/{prefix}-{lane.Name}-{lane.P}-{rank}.json";
            if (!File.Exists(path))
                return null;
            var s = JsonSerializer.Deserialize<Snapshot>(File.ReadAllBytes(path))!;
            if (s.Name != lane.Name || s.P != lane.P || s.Rank != rank || s.Fifth)
                throw new InvalidDataException(path);
            return s;
        }

        // Delete complete Strassen-square orbits. Some layouts admit no
        // cut of the required size, e.g. one singleton and sixteen triples.
        private static Block[]? Cut(Field field, Lane lane, Random rng, Workspace work)
        {
            if (Read(lane, "square", 49) is not { } square)
                return null;
            Block[] blocks = square.Blocks;
            rng.Shuffle(blocks);
            bool[] drop = new bool[blocks.Length];
            bool Pick(int first, int left)
            {
                if (left == 0)
                    return true;
                for (int i = first; i < blocks.Length; i++)
                {
                    int size = blocks[i].Factors.Length / 48;
                    if (size > left || !Pick(i + 1, left - size))
                        continue;
                    drop[i] = true;
                    return true;
                }
                return false;
            }
            foreach (var b in blocks)
                field.Check(b);
            if (!Pick(0, 49 - lane.Rank))
                return null;
            var squareSearch = new Search(field, blocks, rng, work);
            squareSearch.Start();
            if (squareSearch.Errors != 0)
                throw new InvalidDataException("Invalid Strassen square");
            squareSearch.Verify(49);
            lane.Cuts++;
            return blocks.Where((_, i) => !drop[i]).ToArray();
        }

        private static Block[] StartBlocks(Field field, Lane lane, Random rng, Workspace work)
        {
            // The live run already imports these endpoints into LiveDefect.
            // Use them here as starting points for further symmetric moves.
            if (lane.Steps == 0)
            {
                Snapshot? best = null;
                foreach (string prefix in new[] { "linear-cut", "cut", "linear-best", "best" })
                {
                    if (Read(lane, prefix, lane.Rank) is not { } s)
                        continue;
                    if (best == null || s.Errors < best.Errors)
                        best = s;
                }
                if (best != null)
                {
                    foreach (var b in best.Blocks)
                        field.Check(b);
                    return best.Blocks;
                }
            }

            if (lane.Steps % 8 == 7 && Cut(field, lane, rng, work) is { } cut)
                return cut;
            if (lane.Steps % 2 == 1 && lane.Leader.Length != 0)
            {
                // Blocks are immutable between moves. Perturb whole orbits
                // periodically, keeping a separate copy of the best endpoint.
                Block[] blocks = [.. lane.Leader];
                foreach (var b in blocks)
                    field.Check(b);
                if (lane.Steps % 4 == 3 && lane.BestErrors != 0)
                {
                    int changes = rng.Next(1, 4);
                    for (int i = 0; i < changes; i++)
                    {
                        int j = rng.Next(blocks.Length);
                        blocks[j] = field.Draw(blocks[j].Id, rng);
                    }
                }
                return blocks;
            }

            // Alternate maximal free-orbit layouts with random partitions.
            List<Block> fresh = [];
            int left = lane.Rank;
            foreach (var size in field.Types.Select(t => t.Size).Distinct().OrderDescending())
            {
                int[] ids = Enumerable.Range(0, field.Types.Length).Where(i => field.Types[i].Size == size).ToArray();
                bool maximal = lane.Steps % 4 == 2 || lane.Rank < 46 && lane.Steps == 0;
                int n = size == 1 || maximal ? left / size : rng.Next(left / size + 1);
                for (int j = 0; j < n; j++)
                    fresh.Add(field.Draw(ids[rng.Next(ids.Length)], rng));
                left -= n * size;
            }
            return [.. fresh];
        }
    }
}
