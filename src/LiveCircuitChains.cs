using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveQuotient
    {
        internal sealed record ExactExit(PairCircuit.Move[] Path, PairCircuit.Route Leave);
        internal sealed class Expansion(ExactRoot input, string profile, ulong[] packed)
        {
            public readonly ExactRoot Root = input;
            public readonly string Profile = profile;
            public readonly ulong[] Packed = packed;
            public readonly List<ExactExit> Exits = [];
            public readonly Dictionary<string, ulong[]> Starts = [];
            public readonly bool Isolated = input.Cached == null && !PairCircuit.Descents(input.Terms).Any();
            public readonly ulong[] Visited = input.Visited ?? new ulong[packed.Length];
            public readonly int[] Widths = new int[49];
            public int Pivots, Extended, Triple, Chains, Changed, Longest, Remaining, Drops, Collapses;
        }

        private static bool LegalPivot(ulong[] x, int axis, ulong mask, int pivot)
        {
            // Every other selected free factor is XORed with the pivot.
            // Equal factors would create zero products, not a rank-48 step.
            for (ulong m = mask ^ (1UL << pivot); m != 0; m &= m - 1)
            {
                int j = BitOperations.TrailingZeroCount(m);
                if ((ushort)((x[j] ^ x[pivot]) >> (16 * axis)) == 0)
                    return false;
            }
            return true;
        }

        internal const int PivotBudget = 96, ContinuationBudget = 384;

        // Interleave widths, then prefer immediate drops and pivots which
        // occur on few supports of this axis. Break ties reproducibly.
        internal static IEnumerable<(int Slot, int Pivot)> Balanced(Expansion r, Random rng, int budget)
        {
            int[] incidence = new int[144], frequency = new int[3 * 49];
            var choices = new List<(int Slot, int Pivot, bool Drop, int Tie)>();
            for (int s = 0; s < r.Packed.Length; s++)
            {
                int a = (int)(r.Packed[s] >> 48);
                ulong mask = r.Packed[s] & CircuitSupports.All;
                int width = BitOperations.PopCount(mask);
                if ((r.Visited[s] & ~mask) != 0)
                    throw new InvalidDataException("Invalid visited pivot mask");
                frequency[a * 49 + width]++;
                for (ulong m = mask; m != 0; m &= m - 1)
                {
                    int i = BitOperations.TrailingZeroCount(m);
                    incidence[48 * a + i]++;
                    if ((r.Visited[s] & (1UL << i)) == 0)
                        choices.Add((s, i, !LegalPivot(r.Root.Terms, a, mask, i), rng.Next()));
                }
            }
            r.Remaining = choices.Count;
            int Axis(int slot) => (int)(r.Packed[slot] >> 48);
            var widths = choices.GroupBy(p => BitOperations.PopCount(r.Packed[p.Slot] & CircuitSupports.All))
                .OrderBy(g => g.Key == 3).ThenBy(g => g.Count())
                .Select(g => g.OrderByDescending(p => p.Drop)
                    .ThenBy(p => frequency[Axis(p.Slot) * 49 + g.Key])
                    .ThenBy(p => incidence[Axis(p.Slot) * 48 + p.Pivot])
                    .ThenBy(p => p.Tie).ToArray()).ToArray();
            for (int j = 0; j < choices.Count; j++)
            {
                bool any = false;
                foreach (var group in widths)
                {
                    if (j >= group.Length)
                        continue;
                    any = true;
                    yield return (group[j].Slot, group[j].Pivot);
                    if (--budget == 0)
                        yield break;
                }
                if (!any)
                    break;
            }
        }

        internal static Expansion Explore(ExactRoot root, ulong[][] masks, int offset)
        {
            ulong[] terms = root.Terms;
            PairCircuit.Check(terms);
            ulong[] packed = root.Cached ?? Enumerable.Range(0, 3)
                .SelectMany(a => masks[offset + a].Select(m => m >> 48 == 0 ? m | ((ulong)a << 48) : throw new InvalidDataException("Invalid mask")))
                .Order().ToArray();
            if (terms.Length != 48 || root.Visited != null && root.Visited.Length != packed.Length)
                throw new InvalidDataException("Invalid pivot cache");
            ulong previous = 0;
            foreach (ulong word in packed)
            {
                ulong mask = word & CircuitSupports.All;
                if (word <= previous || word >> 48 >= 3 || BitOperations.PopCount(mask) < 2 || !ExactSupports.One(terms, (int)(word >> 48), mask))
                    throw new InvalidDataException("Invalid rank-one support");
                previous = word;
            }
            var r = new Expansion(root, root.Cached == null ? LiveSpan.Profile(terms) : "", packed);
            var rng = new Random(unchecked((int)root.Id * 1640531527));
            var reached = new HashSet<(int, ulong[])>(new ReachedComparer());
            void Reduce(ulong[] x, PairCircuit.Move[] steps)
            {
                void Save(PairCircuit.Route path)
                {
                    if (!reached.Add((steps.Length, path.End)))
                        return;
                    PairCircuit.Check(path.End);
                    r.Exits.Add(new(steps, path));
                }
                if (x.Length < 48)
                {
                    r.Drops++;
                    Save(new(x, [], x));
                    return;
                }
                foreach (var path in PairCircuit.Descents(x))
                    Save(path);
                foreach (var collapse in PairCircuit.Collapses(x))
                {
                    r.Collapses++;
                    Save(new(x, [collapse], PairCircuit.Apply(x, collapse)));
                }
            }

            List<(ulong[] State, PairCircuit.Move Step)> starts = [];
            foreach (var (slot, i) in Balanced(r, rng, root.Cached == null ? PivotBudget : ContinuationBudget))
            {
                ulong word = packed[slot];
                int a = (int)(word >> 48);
                ulong mask = word & CircuitSupports.All;
                int width = BitOperations.PopCount(mask);
                var move = new PairCircuit.Move("exchange", a, i, Mask: mask);
                ulong[] middle = PairCircuit.Apply(terms, move);
                r.Visited[slot] |= 1UL << i;
                r.Remaining--;
                r.Widths[width]++;
                r.Pivots++;
                if (width <= 46)
                    r.Extended++;
                if (width == 3)
                    r.Triple++;
                Reduce(middle, [move]);
                if (middle.Length == 48 && starts.Count < 2 && !starts.Any(s => s.Step.Axis == a && s.Step.Mask == mask))
                    starts.Add((middle, move));
            }
            // Cached passes finish direct coverage only.
            if (root.Cached != null)
                return r;

            // Grow two independent paths before requesting a reduction.
            // Every extension changes the free leg. Prefer a new pair
            // space, but allow one neutral step to cross a flat region.
            HashSet<string> seen = [r.Profile];
            foreach (var (middle, move) in starts)
            {
                var x = middle;
                List<PairCircuit.Move> path = [move];
                string first = LiveSpan.Profile(x);
                if (seen.Add(first))
                    r.Starts.TryAdd(first, x);
                bool neutral = false;
                int limit = 2 + rng.Next(3);
                while (path.Count < limit)
                {
                    var step = Extend(x, path[^1].Axis, rng, seen, neutral);
                    if (step == null)
                        break;
                    var (next, op, key) = step.Value;
                    bool fresh = seen.Add(key);
                    neutral |= !fresh;
                    path.Add(op);
                    x = next;
                    if (fresh)
                    {
                        r.Changed++;
                        r.Starts.TryAdd(key, x);
                    }
                }
                if (path.Count < 2)
                    continue;
                r.Chains++;
                r.Longest = Math.Max(r.Longest, path.Count);
                PairCircuit.Check(x);
                Reduce(x, path.ToArray());
            }
            return r;
        }

        private sealed class ReachedComparer : IEqualityComparer<(int Depth, ulong[] Terms)>
        {
            public bool Equals((int Depth, ulong[] Terms) x, (int Depth, ulong[] Terms) y) =>
                x.Depth == y.Depth && x.Terms.AsSpan().SequenceEqual(y.Terms);
            public int GetHashCode((int Depth, ulong[] Terms) value)
            {
                HashCode hash = new();
                hash.Add(value.Depth);
                foreach (ulong word in value.Terms)
                    hash.Add(word);
                return hash.ToHashCode();
            }
        }

        private static int Priority(ulong mask) => BitOperations.PopCount(mask) switch
        {
            >= 4 and <= 46 => 0,
            3 => 1,
            >= 47 => 2,
            _ => 3
        };

        private static (ulong[] State, PairCircuit.Move Step, string Profile)? Extend(
            ulong[] x, int last, Random rng, HashSet<string> seen, bool requireChange)
        {
            (ulong[], PairCircuit.Move, string)? fallback = null;
            int first = rng.Next(2);
            for (int r = 0; r < 2; r++)
            {
                int a = (last + 1 + ((first + r) % 2)) % 3;
                var supports = ExactSupports.Find(x, a);
                rng.Shuffle(supports.AsSpan());
                int tested = 0;
                foreach (var mask in supports.OrderBy(Priority))
                {
                    int start = rng.Next(48);
                    for (int j = 0; j < 48; j++)
                    {
                        int i = (start + j) % 48;
                        if ((mask & (1UL << i)) == 0 || !LegalPivot(x, a, mask, i))
                            continue;
                        var move = new PairCircuit.Move("exchange", a, i, Mask: mask);
                        var y = PairCircuit.Apply(x, move);
                        string key = LiveSpan.Profile(y);
                        if (!seen.Contains(key))
                            return (y, move, key);
                        if (!requireChange)
                            fallback ??= (y, move, key);
                        tested++;
                        break;
                    }
                    if (tested >= 2)
                        break;
                }
            }
            return fallback;
        }
    }
}
