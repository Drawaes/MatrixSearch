internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        // Exercise the production planner and its commit boundary without a CUDA launch.
        internal int[] TiedControlBatch(int pairs, bool commit)
        {
            var plan = PlanSignedJobsReadOnly(42, pairs, 64, 64);
            if (commit)
            {
                var input = new JointPrepared([], 7, [], [], null, null, 0, 64, 42, [], [], [], null);
                CommitSignedInputs(new(plan, Enumerable.Repeat(input, 2 * pairs).ToArray()));
            }
            return plan.Items.Select(i => TiedLanes.IndexOf(i.TiedLane)).ToArray();
        }
    }

    private sealed partial class LiveDefect
    {
        private static void LowerGpuControls()
        {
            // One millisecond per field system and 12 ms of non-field work
            // per batch. All seven aggregate targets are achievable.
            var gpu = new LowerRankBudget();
            Span<int> planned = stackalloc int[7];
            for (int wave = 0; wave < 1000; wave++)
            {
                gpu.FixedMs += 4;
                gpu.JointMs[6] += 1;
                gpu.SymmetryMs[4] += 3;
                gpu.SymmetryMs[2] += 2;
                gpu.JointMs[5] += 2;
                planned.Clear();
                for (int i = 0; i < 16; i++)
                    planned[gpu.Choose(gpu.PrimeSlots + i, 127, planned) - 40]++;
                for (int i = 0; i < 7; i++) gpu.PrimeMs[i] += planned[i];
                gpu.PrimeSlots += 16;
            }
            for (int i = 0; i < 7; i++)
            {
                int target = LowerRankBudget.Weights[i];
                Require(Enumerable.Range(0, 100).Count(turn => LiveState.LowerRank(turn) == 40 + i) == target,
                    "lower-rank rotation and time budget disagree");
                Require(Math.Abs(gpu.Spent(i) - target * 280) < 4, $"aggregate rank budget R{40 + i}");
            }
            gpu.FixedMs += 1_000;
            planned.Clear();
            Require(gpu.Choose(1, 127, planned) != 46 && gpu.Choose(84, 127, planned) == 46 &&
                gpu.Choose(84, 1, planned) == 40, "rank feedback, coverage floor and exhausted lanes");
        }

        private static void LowerSchedulingControls()
        {
            using var state = new LiveState();
            state.Allocation.Exclude47();
            state.InitializeLoops();
            state.SignedLanes.Add(new() { P = 7, Origin = "H2", Rank = 46 });
            int count = state.TiedLanes.Count;
            int[] expected = Enumerable.Range(0, 16 * count)
                .Where(i => i / count % 8 == 0 || state.TiedLanes[i % count].Rank != 40)
                .Select(i => i % count).ToArray();

            void CheckBatch(LiveState live, int start, int size)
            {
                var prefetched = live.TiedControlBatch(6, false);
                Require(live.TiedVisits == start && live.TiedLanes.Sum(l => l.Visits) == start,
                    "prefetch consumed tied visits");
                var committed = live.TiedControlBatch(size, true);
                Require(prefetched.Take(size).SequenceEqual(committed) &&
                    committed.AsSpan().SequenceEqual(expected.AsSpan(start, size)),
                    "skipped rank-40 positions skewed tied rotation");
            }

            for (int i = 0; i < 24; i += 6) CheckBatch(state, i, 6);
            Require(state.TiedSkipped > 0, "tied cursor never advanced over throttled lanes");
            using var resumed = state.Freeze();
            for (int i = 24; i < expected.Length;)
            {
                int size = Math.Min(1 + i % 6, expected.Length - i);
                CheckBatch(resumed, i, size);
                i += size;
            }
            Require(resumed.TiedLanes.All(l => l.Visits == (l.Rank == 40 ? 2 : 16)),
                "tied per-lane throttle or restart position");

            // The two rank-46 jobs are requests five and six at that rank. A is
            // already reserved when we choose between recent favourite B and unvisited C.
            static LiveState.PrimeLane Lane(string name, long prior, long recent, int rank = 46) => new()
            {
                P = 7,
                Rank = rank,
                Origin = name,
                FeasibleErrors = 8,
                FeasibleBest = new int[rank * Width],
                JointVisits = 1000 + prior,
                BaselineJointVisits = 1000,
                RecentJointVisits = recent
            };
            var lanes = new[] { Lane("A", 1, 1), Lane("B", 3, 3), Lane("C", 0, 20), Lane("D", 5, 1, 45) };
            int[] turns = Enumerable.Range(0, 100).Where(i => LiveState.LowerRank(i) == 46).Take(2).ToArray();
            var picked = new HashSet<LiveState.PrimeLane>();
            Require(LiveState.LowerRepairLane(lanes, turns[0], picked, false) == lanes[0], "joint merit turn");
            picked.Add(lanes[0]);
            picked.Add(lanes[3]);
            Require(LiveState.LowerRepairLane(lanes, turns[1], picked, false) == lanes[2] &&
                lanes[0].JointVisits == 1001, "sixth joint pick lost reserved lane history or counted another rank");
            lanes[0].JointVisits++;
            foreach (var lane in lanes) lane.BaselineJointVisits = -1;
            Require(LiveState.LowerRepairLane(lanes, turns[1], null, false) == lanes[2],
                "sixth joint turn lost on session restart");
        }
    }
}
