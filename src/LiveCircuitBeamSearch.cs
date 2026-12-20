using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveQuotient
    {
        private static IEnumerable<PairCircuit.Move> BeamMoves(ulong[] terms, ulong[] masks, Random rng)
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
                        bool legal = true;
                        for (ulong rest = mask ^ (1UL << i); rest != 0; rest &= rest - 1)
                            if ((ushort)((terms[i] ^ terms[BitOperations.TrailingZeroCount(rest)]) >> (16 * axis)) == 0)
                            {
                                legal = false;
                                break;
                            }
                        if (legal) moves.Add(new("exchange", axis, i, Mask: mask));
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
                            if ((ushort)(diff >> (16 * a)) != 0) continue;
                            int b = (a + 1) % 3, c = (a + 2) % 3;
                            if ((ushort)(diff >> (16 * b)) == 0 || (ushort)(diff >> (16 * c)) == 0) continue;
                            ulong mask = (1UL << i) | (1UL << j);
                            moves.Add(new("exchange", b, i, Mask: mask));
                            moves.Add(new("exchange", c, i, Mask: mask));
                        }
                    }
            }
            rng.Shuffle(CollectionsMarshal.AsSpan(moves));
            // Reserve room for both local and nonlocal branches.
            return moves.Where(m => BitOperations.PopCount(m.Mask) > 2).Take(3)
                .Concat(moves.Where(m => BitOperations.PopCount(m.Mask) == 2).Take(3))
                .Concat(moves).Distinct().Take(BeamWidth);
        }

        // Split off a factor shared with another term, then immediately use
        // that pair. A split alone never counts toward the exchange budget.
        private static (ulong[] Terms, PairCircuit.Move Split, PairCircuit.Move Exchange)? BeamAscent(ulong[] x, Random rng)
        {
            for (int trial = 0; trial < 12; trial++)
            {
                int i = rng.Next(x.Length), j = rng.Next(x.Length), a = rng.Next(3);
                ulong diff = x[i] ^ x[j];
                if ((ushort)diff == 0 || (ushort)(diff >> 16) == 0 || (ushort)(diff >> 32) == 0) continue;
                var split = new PairCircuit.Move("split", a, i, Mask: (ushort)(x[j] >> (16 * a)));
                var y = PairCircuit.Apply(x, split);
                int t = Array.IndexOf(y, x[i] ^ (diff & (65535UL << (16 * a))));
                int u = Array.IndexOf(y, x[j]);
                return (y, split, new("exchange", (a + 1) % 3, t, Mask: (1UL << t) | (1UL << u)));
            }
            return null;
        }

        private static void ReplayBeam(ulong[] root, BeamNode node, int depth, bool exit)
        {
            var terms = root;
            int n = 0, changed = 0;
            foreach (var move in node.Steps)
            {
                if (terms.Length < 48) throw new InvalidDataException("Premature beam exit");
                terms = PairCircuit.Apply(terms, move);
                if (terms.Length > 52) throw new InvalidDataException("Beam ascent limit");
                if (move.Kind == "exchange") n++;
                if (move.Kind is "merge" or "split")
                {
                    if (exit && n == depth && move.Kind == "merge") continue;
                    if (n - changed < BeamDelay) throw new InvalidDataException("Early beam rank change");
                    changed = n;
                }
            }
            bool valid = exit ? terms.Length == 47 && n - changed >= BeamDelay
                              : terms.Length >= 48 && changed == node.LastChange;
            if (!valid || n != depth || !terms.SequenceEqual(node.Terms))
                throw new InvalidDataException("Invalid beam replay");
            PairCircuit.Check(terms);
        }

        private static BeamResult AdvanceBeam(BeamInput input)
        {
            long start = Stopwatch.GetTimestamp();
            var (state, root, masks, known) = input;
            PairCircuit.Check(root);
            foreach (var node in state.Frontier) ReplayBeam(root, node, state.Depth, false);
            if (state.Depth == 0)
            {
                state.Frontier = [new(root, [], [LiveSpan.Profile(root)], 0, 0)];
                state.Home = known.Select(LiveSpan.Profile).Distinct().ToArray();
            }
            List<BeamNode> exits = [];
            for (int layer = 0; layer < BeamSlice; layer++)
            {
                int depth = ++state.Depth;
                bool probe = depth is 8 or 16 or 32;
                var rng = new Random(unchecked((int)(state.Root * 1640531527 + state.Runs * 7919 + depth)));
                List<BeamNode> children = [];
                foreach (var parent in state.Frontier)
                {
                    foreach (var move in BeamMoves(parent.Terms, depth == 1 ? masks : [], rng))
                        Expand(parent, parent.Terms, [move]);
                    if (depth > 1 && parent.Terms.Length < 52 && depth - parent.LastChange > BeamDelay &&
                        BeamAscent(parent.Terms, rng) is { } up)
                        Expand(parent, up.Terms, [up.Split, up.Exchange]);
                }

                void Expand(BeamNode parent, ulong[] terms, PairCircuit.Move[] moves)
                {
                    ulong[] next = PairCircuit.Apply(terms, moves[^1]);
                    state.Exchanges++;
                    state.PeakRank = Math.Max(state.PeakRank, next.Length);
                    bool up = moves.Length > 1;
                    if (up) state.Ascents++;
                    int changed = up ? depth - 1 : parent.LastChange;
                    string profile = LiveSpan.Profile(next);
                    bool returns = parent.Profiles.Contains(profile);
                    double score = .65 * parent.Score + rng.NextDouble();
                    if (moves[^1].Axis != parent.Steps.LastOrDefault()?.Axis) score += .5;
                    var node = new BeamNode(next, [..parent.Steps, ..moves], [..parent.Profiles, profile], changed, score);
                    // Keep the unreduced sibling even when a merge is available.
                    // The cooldown is measured in exchanges, never flips or merges.
                    if (depth - changed >= BeamDelay)
                    {
                        var drops = PairCircuit.Descents(next).Take(3).ToArray();
                        if (next.Length == 48 && drops.Length > 0)
                        {
                            bool familiar = drops.All(r => state.Home.Contains(LiveSpan.Profile(r.End)));
                            if (familiar) state.KnownReturns++;
                            returns |= familiar;
                            if (!familiar) score += 1;
                            if (probe)
                                foreach (var drop in drops)
                                    exits.Add(node with { Terms = drop.End, Steps = [..node.Steps, ..drop.Steps] });
                        }
                        if (next.Length > 48)
                            foreach (var drop in drops)
                            {
                                string key = LiveSpan.Profile(drop.End);
                                bool back = returns || node.Profiles.Contains(key);
                                if (back) state.Penalized++;
                                children.Add(new(drop.End, [..node.Steps, ..drop.Steps], [..node.Profiles, key],
                                    depth, score + (back ? -5 : 1)));
                                state.Reductions++;
                            }
                    }
                    if (returns) state.Penalized++;
                    children.Add(node with { Score = score - (returns ? 5 : 0) });
                }

                // Preserve a lane at each reachable rank, then fill by score.
                var ranked = children.OrderByDescending(c => c.Score)
                    .DistinctBy(c => (c.Terms.Length, c.Profiles[^1])).ToArray();
                state.Frontier = ranked.DistinctBy(c => c.Terms.Length).Concat(ranked).Distinct().Take(BeamWidth).ToArray();
                if (state.Frontier.Length == 0) break;
                if (!probe) continue;
                if (depth == 8) state.At8++;
                if (depth == 16) state.At16++;
                if (depth == 32) state.At32++;
                // At the scheduled depths try a bounded sequence of descents
                // on a copy. Continue the original beam past 8 and 16.
                foreach (var node in state.Frontier)
                {
                    if (node.Terms.Length == 48 || depth - node.LastChange < BeamDelay) continue;
                    BeamNode[] level = [node];
                    while (level.Length > 0 && level[0].Terms.Length > 47)
                        level = level.SelectMany(p => PairCircuit.Descents(p.Terms).Take(4).Select(r =>
                            p with { Terms = r.End, Steps = [..p.Steps, ..r.Steps] })).Take(4).ToArray();
                    exits.AddRange(level);
                }
            }
            var selected = exits.GroupBy(e => LiveSpan.Profile(e.Terms))
                .OrderBy(g => state.Home.Contains(g.Key)).Take(4).Select(g => g.First()).ToArray();
            foreach (var exit in selected) ReplayBeam(root, exit, state.Depth, true);
            state.Slices++;
            state.WorkerMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            return new(state, selected);
        }
    }
}
