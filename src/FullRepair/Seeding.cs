internal static partial class RankGpu
{
    private sealed partial class FullRepairRound
    {
        private int[]? SelectSeed(ref CorePlan plan, Progress[] history, out bool watched)
        {
            watched = false;
            var eligible = pool.Where(t => t.P == prime).ToArray();
            int[]? seed = null;
            if (corner && prime == 5)
                AuditIntactParents();
            if (corner && phase is 1 or 3 or 5)
            {
                var bank = intact.Where(t => t.P == prime).ToArray();
                if (bank.Length > 0)
                {
                    var picks = bank.Where(t => t.Supported == (phase != 3)).ToArray();
                    if (picks.Length == 0)
                        picks = bank;
                    var chosen = picks[rng.Next(picks.Length)];
                    seed = chosen.Terms.ToArray();
                    if (phase == 5 && prime == 3 && chosen.Supported && chosen.Audit is { Gap: > 0 } && cornerStats.LastBonus == 128 &&
                        (cornerStats.WatchFinals < 32 || cell.Visits / 12 % 8 == 0 ||
                         cornerStats.WatchWins > cornerStats.WatchLosses && cornerStats.WatchTrialRank <= cornerStats.WatchControlRank))
                        watched = true;
                    cornerStats = cornerStats with
                    {
                        FromIntact = cornerStats.FromIntact + 1,
                        FromSupported = cornerStats.FromSupported + (chosen.Supported ? 1 : 0)
                    };
                    if (!chosen.Supported && phase != 1 && RankDirection.Find(seed, prime, rng.Next(3)) is { } hit)
                    {
                        int off = RankDirection.Expose(seed, prime, hit);
                        if (Enumerable.Range(0, 47).Count(t => seed[48 * t + off] != 0) != hit.Support)
                            throw new InvalidDataException("Projection direction mismatch");
                        cornerStats = cornerStats with { Exposed = cornerStats.Exposed + 1 };
                    }
                    cell = cell with { FromPool = cell.FromPool + 1 };
                }
            }
            if (corner && phase == 2 && cell.Visits / 12 % 2 == 0)
            {
                var options = projectedPool.Where(t => t.Entry.P == prime).ToArray();
                if (options.Length > 0)
                {
                    seed = options[rng.Next(options.Length)].Entry.Terms.ToArray();
                    fromProjection = true;
                    cornerStats = cornerStats with { ProjectionStarts = cornerStats.ProjectionStarts + 1 };
                    cell = cell with { FromPool = cell.FromPool + 1 };
                }
            }
            if (seed == null && cell.Method != "bridge" && (phase == 0 || phase == 3 || phase == 5))
            {
                var sources = plan.Pivots.Motion.Pool.Where(t => t.P == prime).ToArray();
                int[]? fresh;
                if (sources.Length > 0 && rng.Next(4) == 0)
                {
                    fresh = sources[rng.Next(sources.Length)].Terms;
                    cell = cell with { MotionSeeds = cell.MotionSeeds + 1 };
                }
                else
                {
                    var (f, divisor) = EndpointSource(ref plan, history, rng);
                    fresh = FieldPoint(f, divisor, prime, out _);
                }
                if (fresh is { } exact)
                {
                    if (FieldResidual(exact, prime).Any(v => v != 0))
                        throw new InvalidDataException("Bad 48 control");
                    int off = rng.Next(48) * 48;
                    seed = [.. exact.AsSpan(0, off), .. exact.AsSpan(off + 48)];
                    cell = cell with { Fresh = cell.Fresh + 1 };
                }
            }
            if (seed == null && eligible.Length > 0 && phase != 1 && (cell.Method != "bridge" || phase % 2 == 0))
            {
                var freshPool = eligible.Where(v => v.Truncated != true).ToArray();
                var options = freshPool.Length > 0 && rng.Next(8) != 0 ? freshPool : eligible;
                poolEntry = options[rng.Next(options.Length)];
                seed = poolEntry.Terms.ToArray();
                cell = cell with { FromPool = cell.FromPool + 1 };
            }
            if (seed == null)
            {
                int j = slot % 2 + 2 * rng.Next(2);
                var parent = cell.Method == "bridge" ? plan.Repair.Leaders[j] : plan.Repair.Mobile[j] ?? plan.Repair.Leaders[j];
                if (parent != null)
                {
                    seed = [.. parent.Fixed, .. parent.Terms];
                    cell = cell with { FromRepair = cell.FromRepair + 1 };
                }
            }
            return seed;
        }

        private void AuditIntactParents()
        {
            // Score the archived parents once with the same budget as challengers.
            for (int i = 0; i < intact.Count; i++)
            {
                var entry = intact[i];
                if (entry.P == 5 && entry.Supported && entry.Confirmation == null)
                    entry = entry with
                    {
                        Sample = entry.Sample ?? RankSampleAudit.Measure(entry.Terms, 5, 4),
                        Confirmation = RankSampleAudit.Confirm(entry.Terms)
                    };
                if (entry.P == 5 && entry.Supported && entry.Coverage == null)
                    entry = entry with { Coverage = Cover(entry.Terms) };
                intact[i] = entry;
            }
        }

        // Each pair starts with a control and a treatment. Scoring can append a
        // separate projection pair, so mutation and direction audits use OriginalCount.
        private sealed class Batch(int[] seed, int count, int[] error)
        {
            internal readonly int[] Seed = seed;
            internal readonly int OriginalCount = count;
            internal readonly int[] Error = error;
            internal readonly int[] Wrong = Enumerable.Range(0, 4096).Where(i => error[i] != 0).ToArray();
            internal readonly byte[] Source = Array.ConvertAll(seed, x => (byte)x);
            internal readonly byte[] Target = Array.ConvertAll(Formulas.Target(4), v => (byte)v);
            internal readonly byte[] Weights = Enumerable.Repeat((byte)1, 4096).ToArray();
            internal required byte[] Locks { get; init; }
            internal bool Bridge { get; init; }
            internal int BridgeAxis { get; init; }
            internal int BridgeIndex { get; init; }
            internal bool Watched { get; init; }

            internal bool FillMissing;
            internal bool Crossed;
            internal bool HasIndependent;
            internal int Rotation;
            internal byte[] Second = [];
            internal int MatchedPairs;
            internal int SparseCount;
            internal bool UseGrid;

            internal byte[] Starts = new byte[2256 * count];
            internal int[] Scores = [];
            internal int[] Invalid = [];
            internal int[]? Modes;
            internal int Count => Starts.Length / 2256;

            internal bool Coupled(int i) => Crossed && i % 8 >= 2 && (i / 8 + Rotation) % 3 == (i % 8) / 2 - 1;
            internal bool Independent(int i) => HasIndependent && i % 8 >= 2 && (i / 8 + Rotation + 1) % 3 == (i % 8) / 2 - 1;
        }

        private Batch PrepareBatch(int[] seed, int count, bool watched)
        {
            int n = Math.Min(256, count) & ~1;
            int axis = 0, index = 0, filled = 0;
            var locks = new byte[2256];
            bool bridge = cell.Method == "bridge" && SeedBridge(seed, prime, rng, locks, out axis, out index);
            if (bridge)
                cell = cell with { BridgeSeeds = cell.BridgeSeeds + 1 };
            else if (!corner)
                locks = ExpandLocks(LockBases(seed, prime, rng, out filled));
            if (filled > 0)
                cell = cell with { LiftedSeeds = cell.LiftedSeeds + 1 };
            var batch = new Batch(seed, n, FieldResidual(seed, prime))
            {
                Locks = locks,
                Bridge = bridge,
                BridgeAxis = axis,
                BridgeIndex = index,
                Watched = watched
            };
            if (cell.Method == "weighted")
            {
                Array.Clear(locks);
                foreach (int i in batch.Wrong)
                    batch.Weights[i] = (byte)(3 + rng.Next(6));
                for (int i = 0; i < 4096; i++)
                    if (batch.Target[i] != 0)
                        batch.Weights[i] = Math.Max(batch.Weights[i], (byte)3);
            }
            var changing = Enumerable.Range(0, 141).Where(i => locks.AsSpan(i * 16, 16).Contains((byte)0)).ToArray();
            bool explore = cell.CoverPairs < 8192 || cell.CoverGood > cell.CoverBase || cell.Visits / 6 % 8 == 0;
            var missing = corner && phase == 4 && explore && batch.Wrong.Length is > 0 and <= 9
                ? batch.Wrong.Where(i => batch.Target[i] != 0 && !Enumerable.Range(0, 47).Any(t =>
                    batch.Source[t * 48 + (i >> 8)] * batch.Source[t * 48 + 16 + (i >> 4 & 15)] *
                    batch.Source[t * 48 + 32 + (i & 15)] != 0)).ToArray()
                : Array.Empty<int>();
            batch.FillMissing = missing.Length > 0 && n >= 4 && !watched;

            // Compare coupled changes with ordinary mutations on the same parent.
            // A rotation balances the three nonzero mutation depths across batches.
            double crossStart = timer.Elapsed.TotalMilliseconds;
            var moves = cell.Method == "basis" && batch.Wrong.Length is > 0 and <= 24 && n >= 32 ?
                RankCrossChange.Choices(seed, batch.Error, batch.Wrong, prime, locks, rng, 24) : null;
            batch.Crossed = moves is { Count: > 0 };
            batch.Rotation = batch.Crossed ? rng.Next(3) : 0;
            IndependentPair[] pairs = [];
            if (batch.Crossed && poolEntry != null)
            {
                if (!DirectionMenus.TryGetValue(poolEntry, out var menu))
                {
                    menu = IndependentChanges(batch.Source, batch.Error, prime);
                    DirectionMenus.Add(poolEntry, menu);
                    cell = cell with { DirMenus = cell.DirMenus + 1 };
                }
                pairs = AvailableChanges(menu, locks);
                if (pairs.Length > 0)
                    cell = cell with { DirBatches = cell.DirBatches + 1 };
            }
            batch.HasIndependent = pairs.Length > 0;
            batch.Second = prime == 3 && pairs.Length > 0 ? new byte[n] : [];
            if (batch.FillMissing)
                SeedCoverage(batch.Source, batch.Starts, prime, batch.Wrong, missing, rng);
            else
                MutatePairs(batch, changing, moves, pairs);

            SeedSparsePairs(batch);
            if (batch.MatchedPairs > 0)
                cell = cell with { SecondPairs = cell.SecondPairs + batch.MatchedPairs };
            if (batch.Crossed)
                cell = cell with { CrossBatches = cell.CrossBatches + 1, CrossMs = cell.CrossMs + timer.Elapsed.TotalMilliseconds - crossStart };
            return batch;
        }

        private void MutatePairs(Batch batch, int[] changing, List<RankCrossChange.Move>? moves, IndependentPair[] pairs)
        {
            for (int i = 0; i < batch.Count; i += 2)
            {
                var lane = batch.Starts.AsSpan(i * 2256, 2256);
                if (batch.Second.Length != 0 && batch.Second[i] != 0)
                    continue;
                batch.Source.CopyTo(lane);
                int changes = (i % 8) switch { 0 => 0, 2 => 3, 4 => 8, _ => 18 };
                if (batch.Independent(i))
                {
                    var pick = pairs[rng.Next(pairs.Length)];
                    RankCrossChange.Apply(lane, pick.First, prime);
                    RankCrossChange.Apply(lane, pick.Second, prime);
                    // Match adjacent groups on the parent, basis, moves and sweep count.
                    if (batch.Second.Length != 0 && i % 16 < 8 && i - i % 16 + 16 <= batch.Count)
                    {
                        int otherPair = i - i % 16 + 10 + 2 * ((i / 8 + batch.Rotation + 2) % 3);
                        var next = batch.Starts.AsSpan(otherPair * 2256, 2256);
                        lane.CopyTo(next);
                        if (RankSecondLeg.Apply(next, pick.First, pick.Second, batch.Wrong, batch.Locks, prime, rng))
                        {
                            batch.MatchedPairs++;
                            batch.Second[i] = batch.Second[i + 1] = 1;
                            batch.Second[otherPair] = batch.Second[otherPair + 1] = 2;
                        }
                    }
                    changes = rng.Next(4) == 0 ? 2 : 0;
                }
                else if (batch.Coupled(i))
                {
                    var choice = moves![rng.Next(moves.Count)];
                    RankCrossChange.Apply(lane, choice, prime);
                    if (moves.Count > 1)
                        RankCrossChange.Apply(lane, moves[rng.Next(moves.Count)], prime);
                    changes = rng.Next(4) == 0 ? 2 : 0;
                }
                for (int j = 0; j < changes; j++)
                {
                    int leg = changing[rng.Next(changing.Length)];
                    int k = batch.Wrong.Length == 0 || j % 3 == 2 ? rng.Next(16) :
                        batch.Wrong[rng.Next(batch.Wrong.Length)] >> (8 - 4 * (leg % 3)) & 15;
                    if (batch.Locks[leg * 16 + k] != 0)
                        continue;
                    lane[leg * 16 + k] = (byte)((lane[leg * 16 + k] + rng.Next(1, prime)) % prime);
                }
                var other = batch.Starts.AsSpan((i + 1) * 2256, 2256);
                if (batch.Second.Length != 0 && batch.Second[i] != 0)
                {
                    int j = i - i % 16 + 10 + 2 * ((i / 8 + batch.Rotation + 2) % 3);
                    var next = batch.Starts.AsSpan(j * 2256, 2256);
                    if (rng.Next(2) == 0)
                    {
                        lane.CopyTo(other);
                        next.CopyTo(lane);
                        other.CopyTo(next);
                        batch.Second[i] = batch.Second[i + 1] = 2;
                        batch.Second[j] = batch.Second[j + 1] = 1;
                    }
                    next.CopyTo(batch.Starts.AsSpan((j + 1) * 2256, 2256));
                }
                lane.CopyTo(other);
            }
        }

        // Keep the unmodified pair and the existing paired comparisons.
        // Replace repeated zero-depth starts by coordinated updates on two legs.
        private void SeedSparsePairs(Batch batch)
        {
            if (poolEntry == null || cell.Method != "basis" || batch.Count < 32 || batch.Wrong.Length is 0 or > 12)
                return;
            double mark = timer.Elapsed.TotalMilliseconds;
            if (!SparseMenus.TryGetValue(poolEntry, out var basisMoves))
            {
                basisMoves = RankSparseBatch.Build(batch.Source, prime, 24, new Random(rng.Next()));
                SparseMenus.Add(poolEntry, basisMoves);
                cell = cell with { SparseMenus = cell.SparseMenus + 1 };
            }
            if (basisMoves.Length > 0)
            {
                RankSparseGrid.Move[] picks = [];
                if (prime is 3 or 5 && cell.SparseBatches % 4 != 0)
                {
                    picks = SparseMoveGrids.GetValue(poolEntry, _ => RankSparseGrid.Best(basisMoves, prime, batch.Error, batch.Wrong, rng, 192));
                    batch.UseGrid = picks.Length > 0;
                }
                int first = batch.UseGrid ? rng.Next(picks.Length) : 0;
                for (int i = 8; i < batch.Count; i += 8)
                {
                    var state = batch.Starts.AsSpan(2256 * i, 2256);
                    batch.Source.CopyTo(state);
                    int delta;
                    if (batch.UseGrid)
                    {
                        var m = picks[(first + i / 8 - 1) % picks.Length];
                        delta = RankSparseBatch.Apply(state, basisMoves[m.Id], prime, m.X, m.Y, m.U, m.V, batch.Error);
                        if (delta != m.Cost)
                            throw new InvalidDataException("Sparse grid score mismatch");
                    }
                    else
                        delta = RankSparseBatch.Draw(state, basisMoves, prime, batch.Error, batch.Wrong, rng);
                    if (i == 8 && RankSpanProjection.Wrong(Array.ConvertAll(state.ToArray(), v => (int)v), prime) != batch.Wrong.Length + delta)
                        throw new InvalidDataException("Sparse update mismatch");
                    state.CopyTo(batch.Starts.AsSpan(2256 * (i + 1), 2256));
                    batch.SparseCount += 2;
                }
                cell = cell with { SparseBatches = cell.SparseBatches + 1, SparseLanes = cell.SparseLanes + batch.SparseCount };
                if (batch.UseGrid)
                    cell = cell with { GridBatches = cell.GridBatches + 1, GridLanes = cell.GridLanes + batch.SparseCount };
            }
            cell = cell with { SparseMs = cell.SparseMs + timer.Elapsed.TotalMilliseconds - mark };
        }
    }
}
