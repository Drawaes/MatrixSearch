using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        public static void AllocationControl()
        {
            var state = JsonSerializer.Deserialize<LiveWalk>("""
                {"Batches":195,"Binary49Starts":12,"Visits":[38,24,12,36,24,12,12,13,12,12],
                 "Sources":{"BinaryDiverse":{"Batches":12,"KernelMs":8000}}}
                """)!;
            var diverse = state.Sources["BinaryDiverse"];
            Require(state.NextRoute() == (3, 36, false, false), "legacy square cursor");
            Require(diverse.MeasuredMs == 0 && diverse.KernelMs == 8000, "legacy denominator");
            diverse.Complete([47, 48], 54, 250, 50, 1);
            diverse.Complete([47], 54, 750, 50, 1);
            diverse.Complete([47], 54, 1000, 49, 0);
            Require(state.DiversityRate(50) == 2 && state.DiversityRate(49) == 0 &&
                diverse.PerGpuSecond == 1 && diverse.NovelDescents == 2, "GPU seconds by launch rank");

            var root = Binary.Value[0];
            int[] lower = Inflated(root), start = Inflated(lower);
            state.InitializeGraph();
            var log = new Journal(state, 1, 0, -1, 1, 1, 54, 512, false, [start], "BinaryDiverse");
            state.ObserveBinary(-1, start, false, log);
            state.ObserveBinary(-1, lower, false, log);
            int source = state.Graph.Nodes.FindIndex(n => n.Rank == 49);
            state.ObserveBinary(source, Sandwich(lower, 2, 4, 0, 1, 2), false, log);
            state.Inspect(Pack(root), 2, 1, source, observed: [], journal: log);
            state.Inspect(Pack(Sandwich(root, 2, 4, 0, 1, 2)), 2, 1, source, observed: [], journal: log);
            Require(log.NovelDescents == 1 && state.Graph.FreshDescents > 0,
                "same rank, equivalent edge or known return credited");

            string folder = Directory.CreateDirectory(Path.Combine("tmp", "R10diversity",
                Guid.NewGuid().ToString("N"))).FullName;
            state.Graph.Open(folder);
            state.Graph.Dispose();
            var cold = new LiveWalk();
            cold.InitializeGraph();
            using (cold.Graph)
            {
                cold.Graph.Open(folder);
                var second = new Journal(cold, 2, 0, -1, 1, 1, 54, 512, false, [start], "BinaryDiverse");
                cold.ObserveBinary(-1, lower, false, second);
                Require(cold.Graph.Reentries == 1 && second.NovelDescents == 0, "archive reentry credited");
            }

            state.Pools[3].Add(new(Array.ConvertAll(lower, x => (byte)x), 0, null));
            HashSet<SquarePlan> plans = [];
            long regular = state.Visits[0] - diverse.Batches;
            long before = state.Visits.Sum();
            // Simulate only scheduled route 3 opportunities. Advance
            // the actual visit and the diverted cursor as in Batch.
            for (int i = 0; i < 144; i++)
            {
                var (route, visit, isDiverse, diverted) = state.NextRoute();
                if (diverted)
                {
                    Require(i % 3 == 0 && isDiverse && route == 0 && visit == regular, "diversion phase");
                    state.DivertedSquares++;
                    state.Sources["BinaryDiverse"].Complete([48], 54, 100, 50, 0);
                }
                else
                {
                    Require(route == 3 && visit == i + 36 && !isDiverse, "lost pool or rank-48 turn");
                    if (visit % 3 == 0) plans.Add(SquarePlan.For(state.Binary49Starts++));
                }
                state.Visits[route]++;
                if (i == 40) state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
            }
            Require(state.Visits.Sum() == before + 144 && state.DivertedSquares == 36 &&
                plans.Count == 12 && state.Binary49Starts == 24, "exploration floor and plan rotation");
            state.Binary49Starts++;
            Require(state.DivertSquare(), "stagnant square allocation");
            var plan = SquarePlan.For(state.Binary49Starts);
            var square = state.Sources[plan.Name] = new();
            square.Complete([48], plan.Ceiling, 250, 50, 1);
            Require(!state.DivertSquare(), "productive square recovery");
            square.Complete([48], plan.Ceiling, 5000, 50, 0);
            Require(state.DivertSquare(), "rate comparison");

            var seeds = state.PrepareSquares(1, new Random(42), plan, out var starts);
            var journal = new Journal(state, 42, 3, -1, 1, 1, plan.Ceiling, 512, false,
                seeds, plan.Name, starts, plan.Delay, square);
            journal.Descent(49);
            Require(journal.NovelDescents == 0, "credited alignment reversal");
            journal.Begin(12, null, DeviceKnown.Value);
            journal.Save("sample", 0, 1024, Array.ConvertAll(seeds[0], x => (byte)x));
            state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
            var entry = state.Transitions.Single();
            Require(entry is { Version: 2, Route: 3, Source: -1, Square: not null } &&
                entry.Delayed == plan.Delay && entry.Origin == plan.Name &&
                ReplaySquare(entry.Square).SequenceEqual(seeds[0]), "journal ancestry after upgrade");
            Console.WriteLine("Verified launch rates, novelty, route cursors, 12 square plans and journal ancestry.");
        }
    }
}
