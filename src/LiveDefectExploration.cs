internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        public sealed record Scout(Entry State, int Depth, long Born);
        public sealed record PartialWindow(Entry State, int[] Locked, long Born);
        public sealed record Complement(Entry Left, Entry Right, long Born, bool Mixed);

        internal enum Route { Climb, Solve, Reverse, Mix, Cross, Window }

        // Each generation worker owns distinct slots. Selection observes the
        // scores only after factor deduplication and constructs new arrays.
        // Checkpoints and failed batches never share mutable search state.
        internal sealed partial class Exploration
        {
            internal const int ScoutLimit = 12, PairLimit = 6, Lifetime = 8;
            private const int DepthLimit = 3, Group = 256;
            internal sealed record Choice(Route Route, Entry Parent, int Depth, int[] Support, int Equations)
            {
                internal Score? Result;
                internal int Novelty;
                internal int[] Locked = [];
            }

            internal readonly int prime, start, ceiling;
            private readonly Scout[] sources;
            private readonly int scoutStart, scoutCount;
            private readonly Dictionary<Structure, int> occupancy = [];
            private readonly Complement[] pairs;
            internal readonly Choice?[] choices;
            private readonly Entry[] windowParents;
            private readonly Entry? independent;
            private readonly int island = -1;
            internal int Island(int i) => island >= 0 && Slot(i) == windowStart &&
                choices[windowStart] != null ? island : -1;
            private readonly int windowStart;
            private readonly bool[] windows;
            private readonly WindowStats[] repairs;
            private readonly PartialWindow? partial;
            private readonly long step, islandVisit;

            private Exploration(Population s, int start, int count)
            {
                prime = s.P;
                step = s.Steps;
                partial = s.Partial;
                this.start = start;
                windowParents = prime is 3 or 5 or 7
                    ? s.Archive.Where(e => e.Errors >= 2 && e.Errors <= (s.Rank == 46 ? 20 : 6) && !e.Trap).ToArray() : [];
                if (s.Starts.Length > 0)
                {
                    island = (int)(step % s.Starts.Length);
                    independent = s.Starts[island];
                    islandVisit = step / s.Starts.Length;
                }
                int available = Math.Max(0, count - start);
                windowStart = PairLimit + 3 * ((available + Group - 1) / Group) + 2;
                int slots = (available + 1023) / 1024;
                if (windowParents.Length == 0)
                    slots = independent == null ? 0 : Math.Min(1, slots);
                choices = new Choice?[windowStart + slots];
                windows = new bool[slots];
                repairs = new WindowStats[slots];
                int best = s.Archive.FirstOrDefault(e => !e.Trap)?.Errors ?? 1;
                ceiling = Math.Min(SupportLimit, best + 16);
                var parents = new List<Scout>();
                foreach (var e in s.Archive)
                    if (e.Errors > 0 && e.Errors <= ceiling && (!e.Trap || parents.Count == 0))
                        parents.Add(new(e, 0, s.Steps));
                scoutStart = parents.Count;
                parents.AddRange(s.Scouts.Where(x => x.State.Errors <= ceiling));
                scoutCount = parents.Count - scoutStart;
                // Pair endpoints can contribute to a repair, but cannot
                // restart an uphill chain or earn a scout return.
                foreach (var pair in s.Complements)
                    if (pair.Right.Errors <= ceiling)
                        parents.Add(new(pair.Right, DepthLimit + 1, pair.Born));
                sources = [.. parents];
                foreach (var parent in sources)
                {
                    var shape = Classify(parent.State);
                    occupancy[shape] = occupancy.GetValueOrDefault(shape) + 1;
                }
                pairs = s.Complements;
            }

            internal static Exploration? Create(Population s, int offset, int count) =>
                s.Starts.Length == 0 && s.Scouts.Length == 0 && s.Complements.Length == 0 && !s.Archive.Any(e => e.Errors is > 0 and <= SupportLimit)
                    ? null : new(s, offset + 14, count);

            // Slots 14..19 replay stored pairs once. Slots 20..22 of each
            // group grow the uphill population, repair it and find opposites.
            // The first group's slots 23 and 24 try independent partners.
            internal int Slot(int i)
            {
                int local = i - start;
                if (local < 0)
                    return -1;
                if (local < PairLimit)
                    return local;
                local -= PairLimit;
                if (local is 3 or 4)
                    return windowStart - 5 + local;
                if (local % 1024 == 5 && local / 1024 < windows.Length)
                    return windowStart + local / 1024;
                int lane = local % Group;
                return lane < 3 ? PairLimit + 3 * (local / Group) + lane : -1;
            }

            internal bool Generate(int i, Span<byte> dst, Random rng)
            {
                int slot = Slot(i);
                if (slot < 0)
                    return false;
                if (slot >= windowStart)
                {
                    int k = slot - windowStart;
                    bool external = k == 0 && independent != null;
                    bool resume = !external && partial != null && ((step + k) & 3) == 1;
                    var parent = external ? independent! : resume ? partial!.State : windowParents[rng.Next(windowParents.Length)];
                    int[] locked = resume ? partial!.Locked : [];
                    windows[k] = true;
                    // One quarter of the small-error windows explicitly allow uphill moves.
                    // Decouple the per-island cadence from the number of
                    // starts, which may itself be a multiple of four.
                    long turn = external ? islandVisit + island : step + k;
                    int width = prime == 7 ? Widths[(int)(turn & 3)] : WindowSize;
                    long phase = external ? islandVisit / 4 + island : step / 4 + k;
                    bool direct = prime == 7 && !resume && parent.Errors <= 20 && (phase & 3) != 0;
                    if (!RepairWindow(parent, prime, dst, rng, out var residual, out repairs[k], locked,
                        width: width, direct: direct))
                        return false;
                    if (resume && residual.Length >= parent.Errors)
                        return false;
                    choices[slot] = new(Route.Window, parent, 0, residual, 2) { Locked = repairs[k].Locked! };
                    return true;
                }
                if (slot < PairLimit)
                {
                    if (slot >= pairs.Length || pairs[slot].Mixed)
                        return false;
                    var pair = pairs[slot];
                    if (!Combine(pair.Left, pair.Right, dst, prime, out int canceled, out var mixed))
                        throw new InvalidDataException("Incompatible residual pair");
                    choices[slot] = new(Route.Mix, pair.Left, 0, mixed, canceled);
                    return true;
                }
                if (sources.Length == 0)
                    return false;
                int first = rng.Next(sources.Length);
                if (slot >= windowStart - 2)
                {
                    for (int k = windowStart - 1 - slot; k < pairs.Length; k += 2)
                    {
                        var pair = pairs[k];
                        if (pair.Mixed)
                            continue;
                        for (int t = 0; t < sources.Length; t++)
                        {
                            var other = sources[(first + t) % sources.Length].State;
                            if (other.Factors.AsSpan().SequenceEqual(pair.Left.Factors) ||
                                other.Factors.AsSpan().SequenceEqual(pair.Right.Factors))
                                continue;
                            if (!Combine(other, pair.Right, dst, prime, out int canceled, out var mixed))
                                continue;
                            choices[slot] = new(Route.Cross, other, 0, mixed, canceled);
                            return true;
                        }
                    }
                    return false;
                }
                Route route = (Route)((slot - PairLimit) % 3);
                // Give uphill parents an explicit route back down. Compare
                // up to three systems on the same parent before moving on.
                if (route == Route.Solve && scoutCount > 0 && rng.Next(2) == 0)
                {
                    var scout = sources[scoutStart + rng.Next(scoutCount)];
                    Span<byte> candidate = stackalloc byte[dst.Length];
                    int best = scout.State.Errors;
                    for (int attempt = 0; attempt < 3; attempt++)
                    {
                        if (!Coordinate(scout.State, candidate, prime, false, rng, out int fixedCount, out var result) ||
                            result.Length >= best)
                            continue;
                        candidate[..dst.Length].CopyTo(dst);
                        choices[slot] = new(route, scout.State, scout.Depth, result, fixedCount);
                        best = result.Length;
                        if (best == 0)
                            break;
                    }
                    if (choices[slot] != null)
                        return true;
                }
                for (int q = 0; q < Math.Min(3, sources.Length); q++)
                {
                    var source = sources[(first + q) % sources.Length];
                    int equations = 0;
                    int[] support;
                    if (route == Route.Climb)
                    {
                        if (source.Depth >= DepthLimit || !Uphill(source.State, dst, prime, ceiling, rng, out support))
                            continue;
                    }
                    else
                    {
                        if (!Coordinate(source.State, dst, prime, route == Route.Reverse, rng, out equations, out support))
                            continue;
                        if (route == Route.Reverse && support.Length > ceiling)
                            continue;
                    }
                    choices[slot] = new(route, source.State, source.Depth, support, equations);
                    return true;
                }
                return false;
            }

            internal void Observe(Score score)
            {
                int slot = Slot(score.Id);
                if (slot < 0 || choices[slot] is not { } pick)
                    return;
                if (pick.Support.Length != score.Errors)
                    throw new InvalidDataException("Exploration score mismatch");
                pick.Result = score;
            }

            // Jaccard distance on (position, field value) pairs. Opposite
            // residues at the same position are distinct features.
            internal static int Distance(ReadOnlySpan<int> x, ReadOnlySpan<int> y)
            {
                int i = 0, j = 0, shared = 0;
                while (i < x.Length && j < y.Length)
                {
                    if (x[i] == y[j])
                    {
                        shared++;
                        i++;
                        j++;
                    }
                    else if (x[i] < y[j])
                        i++;
                    else
                        j++;
                }
                int union = x.Length + y.Length - shared;
                return union == 0 ? 0 : 1024 * (union - shared) / union;
            }

            internal void Finish(Population s, FactorComparer comparer, List<Entry> next)
            {
                long now = s.Steps + 1;
                var scouts = s.Scouts.Where(x => now - x.Born < Lifetime && x.State.Errors <= ceiling).ToList();
                var retained = new List<Complement>();
                for (int k = 0; k < pairs.Length; k++)
                {
                    var pair = pairs[k];
                    if (choices[k] != null)
                        pair = pair with { Mixed = true };
                    if (!pair.Mixed || now - pair.Born < Lifetime)
                        retained.Add(pair);
                }

                Entry Checked(Choice pick)
                {
                    var v = pick.Result!.Value;
                    var f = comparer.Get(v.Id);
                    foreach (var e in next)
                        if (e.Errors == v.Errors && e.Factors.AsSpan().SequenceEqual(f))
                            return e;
                    var child = Inspect(f.ToArray(), v.Errors, [v.A, v.B, v.C], prime);
                    s.Checks++;
                    if (!child.Support.AsSpan().SequenceEqual(pick.Support))
                        throw new InvalidDataException("Exploration residual mismatch");
                    return child;
                }

                var candidates = new List<Choice>();
                s.WindowTrials += windows.AsSpan().Count(true);
                if (independent != null && windows.Length > 0 && windows[0])
                    s.IndependentWindows++;
                if (now - s.Partial?.Born >= Lifetime)
                    s.Partial = null;
                foreach (var repair in repairs)
                {
                    if (repair.Width > 0)
                    {
                        int i = Array.IndexOf(Widths, repair.Width);
                        s.WidthTrials[i]++;
                        if (repair.Rejected)
                            s.WidthRejected[i]++;
                        if (repair.Cached)
                            s.CachedCuts++;
                        if (repair.Escape)
                            s.EscapeWindows++;
                    }
                    if (repair.Bridged)
                        s.WindowBridges++;
                    if (repair.Resumed)
                        s.WindowResumes++;
                    s.WindowPasses += repair.Passes;
                    s.WindowConflicts += repair.Conflicts;
                    s.WindowExchanges += repair.Exchanges;
                    s.WindowGains += repair.Gains;
                }
                Choice? sparse = null, projected = null;
                int best = next.Where(e => !e.Trap).Min(e => (int?)e.Errors) ?? 4097;
                Choice? improvement = null;
                Span<int> ranks = stackalloc int[3];
                foreach (var pick in choices)
                {
                    if (pick?.Result is not { } v)
                        continue;
                    if (pick.Route == Route.Window)
                    {
                        s.WindowScored++;
                        if (v.Errors == 0)
                            s.WindowExact++;
                        FlatteningRanks(pick.Support, prime, ranks);
                        if (ranks is [1, 1, 1])
                            continue;
                        if (sparse?.Result is not { } a || (v.Errors, v.Total).CompareTo((a.Errors, a.Total)) < 0)
                            sparse = pick;
                        if (projected?.Result is not { } b ||
                            (v.Minimum, v.Total, v.Errors).CompareTo((b.Minimum, b.Total, b.Errors)) < 0)
                            projected = pick;
                        continue;
                    }
                    if (pick.Route == Route.Solve)
                    {
                        s.MultiRepairs++;
                        s.EquationsFixed += pick.Equations;
                    }
                    if (pick.Route is Route.Mix or Route.Cross)
                    {
                        s.Recombined++;
                        s.Canceled += pick.Equations;
                    }
                    if (pick.Route == Route.Cross)
                        s.CrossMixes++;
                    if (pick.Route is Route.Mix or Route.Cross && v.Errors >= best)
                        continue;
                    if (pick.Route == Route.Solve && v.Errors >= best &&
                        (pick.Depth is 0 or > DepthLimit || v.Errors >= pick.Parent.Errors))
                        continue;
                    FlatteningRanks(pick.Support, prime, ranks);
                    if (ranks is [1, 1, 1])
                        continue;
                    if (pick.Depth is > 0 and <= DepthLimit && v.Errors < pick.Parent.Errors)
                        s.ScoutReturns++;
                    if (v.Errors < best)
                    {
                        best = v.Errors;
                        improvement = pick;
                    }
                    if (v.Errors == 0 || v.Errors > ceiling || pick.Route is not (Route.Climb or Route.Reverse))
                        continue;
                    int novelty = 1024;
                    foreach (var parent in sources)
                        novelty = Math.Min(novelty, Distance(pick.Support, parent.State.Support));
                    if (novelty == 0)
                        continue;
                    // Prefer underrepresented rank/fiber shapes as well as
                    // signed support distance. Exact residuals stay unique.
                    int frequency = occupancy.GetValueOrDefault(Classify(pick.Support, ranks));
                    pick.Novelty = novelty * (2 + frequency) / (1 + frequency);
                    candidates.Add(pick);
                }
                if (improvement != null)
                {
                    next.Add(Checked(improvement));
                    s.Admitted++;
                }
                // Both original errors must be absent. Preserve independent
                // Hamming and span winners even when the old two-error family
                // dominates the global bins, without retaining a trap.
                void KeepWindow(Choice pick)
                {
                    var child = Checked(pick);
                    if (!child.Support.AsSpan().SequenceEqual(pick.Support) ||
                        child.Support.Any(x => pick.Locked.Any(y => x >> 8 == y >> 8)))
                        throw new InvalidDataException("Window left an original error");
                    if (child.Errors is >= 2 and <= SupportLimit && !child.Trap &&
                        child.Errors < (s.Partial?.State.Errors ?? int.MaxValue))
                        s.Partial = new(child, pick.Locked, now);
                    if (!next.Contains(child))
                    {
                        next.Add(child);
                        s.Admitted++;
                    }
                    s.WindowKept++;
                }
                if (sparse != null)
                    KeepWindow(sparse);
                if (projected != null && projected != sparse)
                    KeepWindow(projected);

                // Greedy farthest-first admissions, with separate quotas for
                // uphill scouts and compatible cancellation partners.
                Span<byte> scratch = stackalloc byte[s.Rank * Width];
                int climbs = 0, added = 0;
                while (candidates.Count > 0 && (climbs < 2 || added < 2))
                {
                    var pick = candidates.MaxBy(x => x.Novelty)!;
                    candidates.Remove(pick);
                    if (pick.Novelty == 0)
                        break;
                    if (pick.Route == Route.Climb)
                    {
                        if (climbs >= 2)
                            continue;
                        scouts.Add(new(Checked(pick), pick.Depth + 1, now));
                        climbs++;
                        s.UphillAdmissions++;
                    }
                    else
                    {
                        if (added >= 2)
                            continue;
                        var right = Checked(pick);
                        if (!Combine(pick.Parent, right, scratch, prime, out _, out _))
                            continue;
                        if (retained.Count >= PairLimit)
                        {
                            int old = retained.FindIndex(x => x.Mixed);
                            if (old < 0)
                                continue;
                            retained.RemoveAt(old);
                        }
                        retained.Add(new(pick.Parent, right, now, false));
                        added++;
                        s.PairsStored++;
                    }
                    foreach (var other in candidates)
                        other.Novelty = Math.Min(other.Novelty, 2 * Distance(pick.Support, other.Support));
                }
                s.Scouts = scouts.TakeLast(ScoutLimit).ToArray();
                s.Complements = [.. retained];
            }
        }
    }
}
