using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveQuotient
    {
        internal static List<PairCircuit.Move> BeamMoves(ulong[] terms, ulong[] masks, Random rng)
        {
            List<PairCircuit.Move> moves = [];
            if (masks.Length != 0)
            {
                // The cache packs the axis above bit 47 only for the root.
                foreach (ulong word in masks)
                {
                    ulong mask = word & ((1UL << 48) - 1);
                    int axis = (int)(word >> 48);
                    if (axis >= 3 || BitOperations.PopCount(mask) < 2 || !ExactSupports.One(terms, axis, mask))
                        throw new InvalidDataException("Invalid beam support");
                    for (ulong m = mask; m != 0; m &= m - 1)
                    {
                        int i = BitOperations.TrailingZeroCount(m);
                        if (LegalPivot(terms, axis, mask, i))
                            moves.Add(new("exchange", axis, i, Mask: mask));
                    }
                }
            }
            else
            {
                // Dense supports and every two-term exchange have bounded cost
                // even when a split introduces a kernel in the pair map.
                moves.AddRange(PairCircuit.Exchanges(terms));
                for (int i = 0; i < terms.Length; i++)
                    for (int j = 0; j < i; j++)
                    {
                        ulong diff = terms[i] ^ terms[j];
                        for (int a = 0; a < 3; a++)
                        {
                            if ((ushort)(diff >> (16 * a)) != 0)
                                continue;
                            int b = (a + 1) % 3, c = (a + 2) % 3;
                            if ((ushort)(diff >> (16 * b)) == 0 || (ushort)(diff >> (16 * c)) == 0)
                                continue;
                            ulong mask = (1UL << i) | (1UL << j);
                            moves.Add(new("exchange", b, i, Mask: mask));
                            moves.Add(new("exchange", c, i, Mask: mask));
                        }
                    }
            }
            rng.Shuffle(CollectionsMarshal.AsSpan(moves));
            return moves;
        }

        internal static IEnumerable<PairCircuit.Move> BeamSingles(List<PairCircuit.Move> moves)
        {
            // Reserve room for both local and nonlocal branches.
            return moves.Where(m => BitOperations.PopCount(m.Mask) > 2).Take(3)
                .Concat(moves.Where(m => BitOperations.PopCount(m.Mask) == 2).Take(3))
                .Concat(moves).Distinct().Take(BeamWidth);
        }

        internal sealed record BeamRoute(BeamNode Parent, PairCircuit.Move[] Steps, ulong[] End);

        // Choose a connected sequence before pruning. Each pivot must be
        // private to its support among the remaining supports, so their
        // pair sums survive unchanged. Only the free legs and order change.
        internal static BeamRoute? CoordinateBeam(BeamNode parent, List<PairCircuit.Move> moves, BeamState state, int size)
        {
            var sample = moves.DistinctBy(m => (m.Axis, m.Mask)).Take(64)
                .OrderByDescending(m => BitOperations.PopCount(m.Mask) > 2).ToArray();
            var path = new PairCircuit.Move[size];
            int budget = BeamPairBudget;
            return Extend(0, 0);

            BeamRoute? Extend(int index, ulong used)
            {
                for (int k = 0; k < sample.Length && budget > 0; k++)
                {
                    var candidate = sample[k];
                    if ((used & (1UL << k)) != 0 || index > 0 &&
                        (candidate.Axis != path[0].Axis || (candidate.Mask & path[index - 1].Mask) == 0))
                        continue;
                    // Reject prefixes that have already lost a private pivot.
                    ulong remaining = candidate.Mask;
                    bool possible = true;
                    for (int j = index - 1; j >= 0; j--)
                    {
                        if ((path[j].Mask & ~remaining) == 0)
                        {
                            possible = false;
                            break;
                        }
                        remaining |= path[j].Mask;
                    }
                    if (!possible)
                        continue;
                    path[index] = candidate;
                    if (index + 1 < size)
                    {
                        if (index > 0)
                            budget--;
                        if (Extend(index + 1, used | (1UL << k)) is { } result)
                            return result;
                        continue;
                    }
                    budget--;
                    if (size == 2)
                        state.PairAttempts++;
                    if (size == 3)
                        state.TripleAttempts++;
                    if (size == 4)
                        state.QuadAttempts++;
                    if (TransportBeam(parent, path) is { } route)
                        return route;
                }
                return null;
            }
        }

        private static bool CanFinishBeam(ulong[] terms, PairCircuit.Move op, int pivot, ulong last)
        {
            // Shared legs all receive the same XOR, so only collisions with
            // untouched legs depend on the choice of private pivot.
            ulong shared = op.Mask & last;
            int shift = 16 * op.Axis;
            for (ulong m = shared; m != 0; m &= m - 1)
            {
                int i = BitOperations.TrailingZeroCount(m);
                if (!LegalPivot(terms, op.Axis, shared, i))
                    continue;
                ulong updated = terms[i] ^ terms[pivot];
                ulong other = last & ~shared;
                while (other != 0)
                {
                    int j = BitOperations.TrailingZeroCount(other);
                    if ((ushort)((updated ^ terms[j]) >> shift) == 0)
                        break;
                    other &= other - 1;
                }
                if (other == 0)
                    return true;
            }
            return false;
        }

        private static BeamRoute? TransportBeam(BeamNode parent, PairCircuit.Move[] path)
        {
            var terms = parent.Terms;
            var steps = (PairCircuit.Move[])path.Clone();
            Span<int> map = stackalloc int[52];
            ulong changed = 0;
            for (int n = 0; n < steps.Length; n++)
            {
                var op = steps[n];
                ulong future = 0;
                for (int k = n + 1; k < steps.Length; k++)
                    future |= steps[k].Mask;
                ulong choices = op.Mask & ~future;
                // Finish on a product modified by the previous exchange.
                if (future == 0)
                    choices &= changed;
                int pivot = -1;
                while (choices != 0)
                {
                    int i = BitOperations.TrailingZeroCount(choices);
                    if (LegalPivot(terms, op.Axis, op.Mask, i) &&
                        (n != steps.Length - 2 || CanFinishBeam(terms, op, i, future)))
                    {
                        pivot = i;
                        break;
                    }
                    choices &= choices - 1;
                }
                if (pivot < 0)
                    return null;
                steps[n] = op with { I = pivot };
                var next = PairCircuit.Apply(terms, steps[n]);
                ulong leg = terms[pivot] & (65535UL << (16 * op.Axis));
                // Map the union once so duplicate products have consistent
                // identities across all remaining masks.
                ulong occupied = 0;
                changed = 0;
                for (ulong m = future; m != 0; m &= m - 1)
                {
                    int i = BitOperations.TrailingZeroCount(m);
                    bool touched = (op.Mask & (1UL << i)) != 0;
                    ulong term = touched ? terms[i] ^ leg : terms[i];
                    int j = Array.IndexOf(next, term);
                    while (j >= 0 && (occupied & (1UL << j)) != 0)
                        j = Array.IndexOf(next, term, j + 1);
                    if (j < 0)
                        throw new InvalidDataException("Missing transported beam product");
                    map[i] = j;
                    occupied |= 1UL << j;
                    if (touched)
                        changed |= 1UL << j;
                }
                for (int k = n + 1; k < steps.Length; k++)
                {
                    ulong mask = 0;
                    for (ulong m = steps[k].Mask; m != 0; m &= m - 1)
                        mask |= 1UL << map[BitOperations.TrailingZeroCount(m)];
                    steps[k] = steps[k] with { Mask = mask };
                }
                terms = next;
            }
            return new(parent, steps, terms);
        }

        // Split off a factor shared with another term, then immediately use
        // that pair. A split alone never counts toward the exchange budget.
        private static (ulong[] Terms, PairCircuit.Move Split, PairCircuit.Move Exchange)? BeamAscent(ulong[] x, Random rng)
        {
            for (int trial = 0; trial < 12; trial++)
            {
                int i = rng.Next(x.Length), j = rng.Next(x.Length), a = rng.Next(3);
                ulong diff = x[i] ^ x[j];
                if ((ushort)diff == 0 || (ushort)(diff >> 16) == 0 || (ushort)(diff >> 32) == 0)
                    continue;
                var split = new PairCircuit.Move("split", a, i, Mask: (ushort)(x[j] >> (16 * a)));
                var y = PairCircuit.Apply(x, split);
                int t = Array.IndexOf(y, x[i] ^ (diff & (65535UL << (16 * a))));
                int u = Array.IndexOf(y, x[j]);
                return (y, split, new("exchange", (a + 1) % 3, t, Mask: (1UL << t) | (1UL << u)));
            }
            return null;
        }

        internal static void ReplayBeam(ulong[] root, BeamNode node, int depth, bool exit)
        {
            var terms = root;
            int n = 0, changed = 0;
            foreach (var move in node.Steps)
            {
                if (terms.Length < 48)
                    throw new InvalidDataException("Premature beam exit");
                int rank = terms.Length;
                terms = PairCircuit.Apply(terms, move);
                if (terms.Length > 52)
                    throw new InvalidDataException("Beam ascent limit");
                if (move.Kind is not ("exchange" or "flip" or "merge" or "split") ||
                    (move.Kind == "exchange" && terms.Length != rank))
                    throw new InvalidDataException("Invalid beam move");
                if (move.Kind == "exchange")
                    n++;
                if (move.Kind is "merge" or "split")
                {
                    if (exit && n == depth && move.Kind == "merge")
                        continue;
                    if (n - changed < BeamDelay)
                        throw new InvalidDataException("Early beam rank change");
                    changed = n;
                }
            }
            bool valid = exit ? terms.Length == 47 && n - changed >= BeamDelay
                              : terms.Length >= 48 && changed == node.LastChange;
            if (!valid || n != depth || !terms.SequenceEqual(node.Terms))
                throw new InvalidDataException("Invalid beam replay");
            PairCircuit.Check(terms);
        }

        internal static BeamResult AdvanceBeam(BeamInput input)
        {
            long start = Stopwatch.GetTimestamp();
            var (state, root, masks, known) = input;
            PairCircuit.Check(root);
            foreach (var node in state.Frontier)
                ReplayBeam(root, node, state.Depth, false);
            if (state.Depth == 0)
            {
                state.Frontier = [new(root, [], [LiveSpan.Profile(root)], 0, 0)];
                state.Home = known.Select(LiveSpan.Profile).Distinct().ToArray();
            }
            List<BeamNode> exits = [];
            List<BeamRoute>[] routes = [[], [], [], []];
            for (int layer = 0; layer < BeamSlice; layer++)
            {
                int depth = ++state.Depth;
                bool probe = depth is 8 or 16 or 32;
                var rng = new Random(unchecked((int)(state.Root * 1640531527 + state.Runs * 7919 + depth)));
                List<BeamNode> children = [];
                foreach (var parent in state.Frontier)
                {
                    var moves = BeamMoves(parent.Terms, depth == 1 ? masks : [], rng);
                    for (int size = 2; size <= BeamSlice - layer; size++)
                        if (CoordinateBeam(parent, moves, state, size) is { } route)
                            routes[layer + size - 1].Add(route);
                    foreach (var move in BeamSingles(moves))
                        Expand(parent, parent.Terms, [move]);
                    if (depth > 1 && parent.Terms.Length < 52 && depth - parent.LastChange > BeamDelay &&
                        BeamAscent(parent.Terms, rng) is { } up)
                        Expand(parent, up.Terms, [up.Split, up.Exchange]);
                }
                foreach (var route in routes[layer])
                    Expand(route.Parent, route.End, route.Steps, true);

                void Expand(BeamNode parent, ulong[] terms, PairCircuit.Move[] moves, bool coordinated = false)
                {
                    ulong[] next = coordinated ? terms : PairCircuit.Apply(terms, moves[^1]);
                    int count = coordinated ? moves.Length : 1;
                    state.Exchanges += count;
                    if (count == 2)
                        state.PairedMoves++;
                    if (count == 3)
                        state.TripleMoves++;
                    if (count == 4)
                        state.QuadMoves++;
                    state.PeakRank = Math.Max(state.PeakRank, next.Length);
                    bool up = moves[0].Kind == "split";
                    if (up)
                        state.Ascents++;
                    int changed = up ? depth - 1 : parent.LastChange;
                    string profile = LiveSpan.Profile(next);
                    bool returns = parent.Profiles.Contains(profile);
                    double score = .65 * parent.Score + rng.NextDouble();
                    if (moves[^1].Axis != parent.Steps.LastOrDefault()?.Axis)
                        score += .5;
                    if (coordinated)
                        score += .5 * (count - 1);
                    var node = new BeamNode(next, [.. parent.Steps, .. moves], [.. parent.Profiles, profile], changed, score,
                        parent.Pairs + (count == 2 ? 1 : 0), parent.Triples + (count == 3 ? 1 : 0),
                        parent.Quads + (count == 4 ? 1 : 0));
                    // Keep the unreduced sibling even when a merge is available.
                    // The cooldown is measured in exchanges, never flips or merges.
                    if (depth - changed >= BeamDelay)
                    {
                        var drops = PairCircuit.Descents(next).Take(3).ToArray();
                        if (next.Length == 48 && drops.Length > 0)
                        {
                            bool familiar = drops.All(r => state.Home.Contains(LiveSpan.Profile(r.End)));
                            if (familiar)
                                state.KnownReturns++;
                            returns |= familiar;
                            if (!familiar)
                                score += 1;
                            if (probe)
                                foreach (var drop in drops)
                                    exits.Add(node with { Terms = drop.End, Steps = [.. node.Steps, .. drop.Steps] });
                        }
                        if (next.Length > 48)
                            foreach (var drop in drops)
                            {
                                string key = LiveSpan.Profile(drop.End);
                                bool back = returns || node.Profiles.Contains(key);
                                if (back)
                                    state.Penalized++;
                                children.Add(new(drop.End, [.. node.Steps, .. drop.Steps], [.. node.Profiles, key],
                                    depth, score + (back ? -5 : 1), node.Pairs, node.Triples, node.Quads));
                                state.Reductions++;
                            }
                    }
                    if (returns)
                        state.Penalized++;
                    children.Add(node with { Score = score - (returns ? 5 : 0) });
                }

                // Preserve a lane at each reachable rank, then fill by score.
                var ranked = children.OrderByDescending(c => c.Score)
                    .DistinctBy(c => (c.Terms.Length, c.Profiles[^1])).ToArray();
                state.Frontier = ranked.DistinctBy(c => c.Terms.Length).Concat(ranked).Distinct().Take(BeamWidth).ToArray();
                if (state.Frontier.Length == 0 && !routes.Skip(layer + 1).Any(r => r.Count != 0))
                    break;
                if (!probe)
                    continue;
                if (depth == 8)
                    state.At8++;
                if (depth == 16)
                    state.At16++;
                if (depth == 32)
                    state.At32++;
                // At the scheduled depths try a bounded sequence of descents
                // on a copy. Continue the original beam past 8 and 16.
                foreach (var node in state.Frontier)
                {
                    if (node.Terms.Length == 48 || depth - node.LastChange < BeamDelay)
                        continue;
                    BeamNode[] level = [node];
                    while (level.Length > 0 && level[0].Terms.Length > 47)
                        level = level.SelectMany(p => PairCircuit.Descents(p.Terms).Take(4).Select(r =>
                            p with { Terms = r.End, Steps = [.. p.Steps, .. r.Steps] })).Take(4).ToArray();
                    exits.AddRange(level);
                }
            }
            var selected = exits.GroupBy(e => LiveSpan.Profile(e.Terms))
                .OrderBy(g => state.Home.Contains(g.Key)).Take(4).Select(g => g.MaxBy(e => (e.Quads, e.Triples, e.Pairs))!).ToArray();
            foreach (var exit in selected)
                ReplayBeam(root, exit, state.Depth, true);
            state.Slices++;
            state.WorkerMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            return new(state, selected);
        }
    }
}
