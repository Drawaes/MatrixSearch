internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        // Keep orientation: the same shape can need a different free leg
        // after a cyclic permutation. The fiber mask marks axes along which
        // two residual entries share the other two coordinates.
        public readonly record struct Structure(int Band, int A, int B, int C, int Fibers)
        {
            internal bool Trap => A == 1 && B == 1 && C == 1;
        }

        public readonly record struct Edge(Structure From, int Move, Structure To);
        public readonly record struct Transition(Edge Edge, int Visits, int Wins, long Last)
        {
            internal double Yield => (double)Wins / (Visits + 2);
        }

        // Size includes one sentinel so a zero-residual prediction is tracked.
        internal readonly record struct Trial(int Source, Edge Edge, int Size, bool Replay);
        internal const int TransitionLimit = 256, SupportLimit = 64;

        internal static Structure Classify(Entry e) => Classify(e.Support, e.ResidualRanks);

        internal static Structure Classify(ReadOnlySpan<int> support, ReadOnlySpan<int> ranks)
        {
            int band = support.Length switch
            {
                <= 2 => support.Length,
                <= 4 => 4,
                <= 8 => 8,
                <= 16 => 16,
                <= 32 => 32,
                <= SupportLimit => SupportLimit,
                _ => 4096
            };
            Span<ulong> seen = stackalloc ulong[12];
            seen.Clear();
            int fibers = 0;
            foreach (int item in support)
            {
                int id = item >> 8;
                for (int a = 0; a < 3; a++)
                {
                    ref ulong mask = ref seen[4 * a + ((id >> 6) & 3)];
                    ulong bit = 1UL << (id & 63);
                    if ((mask & bit) != 0)
                        fibers |= 1 << a;
                    mask |= bit;
                    id = ((id << 4) & 4095) | (id >> 8);
                }
                if (fibers == 7)
                    break;
            }
            return new(band, Math.Min(4, ranks[0]), Math.Min(4, ranks[1]), Math.Min(4, ranks[2]), fibers);
        }

        private static object TransitionSummary(Population s) => new
        {
            Classes = s.Archive.GroupBy(Classify).Select(g => new
            {
                Shape = g.Key,
                Count = g.Count(),
                Errors = g.Min(e => e.Errors),
                Total = g.Min(e => e.Total)
            }).ToArray(),
            Edges = s.Transitions.Length,
            Best = s.Transitions.Where(t => t.Wins > 0).OrderByDescending(t => t.Yield).Take(3).ToArray()
        };

        // Only Select mutates this batch-local model. Generation workers read
        // it concurrently. Neither the buffer nor a trial retains parent arrays.
        internal sealed class TransitionPlan
        {
            internal readonly Dictionary<Edge, Transition> Edges = new(TransitionLimit);
            internal readonly List<(int Index, Structure Shape)> Sources = [];
            internal readonly List<(int Index, Edge Edge)> Targets = [];
            internal int BestErrors = 4097;

            internal static TransitionPlan? Create(Population s)
            {
                if (!s.Archive.Any(e => e.Errors is > 0 and <= SupportLimit))
                    return null;
                var plan = new TransitionPlan();
                foreach (var t in s.Transitions)
                    plan.Edges[t.Edge] = t;
                var preferred = new Dictionary<Structure, Transition>();
                foreach (var t in s.Transitions)
                    if (t.Wins > 0 && (!preferred.TryGetValue(t.Edge.From, out var prior) || t.Yield > prior.Yield))
                        preferred[t.Edge.From] = t;
                for (int i = 0; i < s.Archive.Length; i++)
                {
                    var e = s.Archive[i];
                    if (!e.Trap)
                        plan.BestErrors = Math.Min(plan.BestErrors, e.Errors);
                    if (e.Errors is <= 0 or > SupportLimit)
                        continue;
                    var shape = Classify(e);
                    plan.Sources.Add((i, shape));
                    if (preferred.TryGetValue(shape, out var target))
                        plan.Targets.Add((i, target.Edge));
                }
                return plan;
            }

            internal Transition[] Finish(long step)
            {
                if (Edges.Count <= TransitionLimit)
                    return [.. Edges.Values];
                // Retain recent exploration alongside productive older edges.
                return Edges.Values.OrderByDescending(t => t.Last - step + 32 * t.Yield)
                    .Take(TransitionLimit).ToArray();
            }
        }

        private static void Learn(TransitionPlan plan, Population s, Trial trial, Score score, Span<Score> bins)
        {
            if (trial.Size != score.Errors + 1)
                throw new InvalidDataException("Directed Hamming mismatch");
            var parent = s.Archive[trial.Source];
            var edge = trial.Edge;
            bool novel = !plan.Edges.TryGetValue(edge, out var previous);
            bool escape = edge.From.Trap && !edge.To.Trap && score.Errors > 0;
            bool gain = !edge.To.Trap && (score.Errors == 0 ||
                !edge.From.Trap && (score.Errors < parent.Errors ||
                score.Errors <= parent.Errors + 2 && (score.Total < parent.Total || score.Minimum < parent.Minimum)));
            bool breakthrough = !edge.To.Trap && score.Errors < plan.BestErrors;
            bool win = gain || breakthrough || escape && score.Errors <= parent.Errors + 4;
            int visits = previous.Visits, wins = previous.Wins;
            if (visits >= 32)
            {
                visits /= 2;
                wins /= 2;
            }
            plan.Edges[edge] = new(edge, visits + 1, wins + (win ? 1 : 0), s.Steps + 1);
            s.Directed++;
            if (trial.Replay)
                s.Replayed++;
            if (novel)
                s.Novel++;
            if (gain)
                s.TransitionGains++;
            if (escape)
                s.TransitionEscapes++;
            if (breakthrough)
            {
                s.TransitionBests++;
                plan.BestErrors = score.Errors;
            }
            // Preserve a useful child and a new route across a plateau, in
            // addition to all existing independent objectives and frontiers.
            if (win)
                Insert(bins[..1], score, 3);
            if (novel && !edge.To.Trap && score.Errors <= parent.Errors + 6)
                Insert(bins[1..], score, 3);
        }

        internal static bool Direct(TransitionPlan plan, Population s, Span<byte> dst, Random rng, out Trial trial)
        {
            trial = default;
            bool replay = plan.Targets.Count > 0 && rng.Next(2) == 0;
            int index;
            Structure from;
            Edge target = default;
            if (replay)
            {
                (index, target) = plan.Targets[rng.Next(plan.Targets.Count)];
                from = target.From;
            }
            else
                (index, from) = plan.Sources[rng.Next(plan.Sources.Count)];
            var parent = s.Archive[index];
            Span<byte> factors = stackalloc byte[47 * Width];
            factors = factors[..parent.Factors.Length];
            Span<int> support = stackalloc int[SupportLimit];
            Span<int> ranks = stackalloc int[3];
            int best = int.MinValue;
            int start = rng.Next(12);
            for (int k = 0; k < 6; k++)
            {
                // A replay must reach the learned destination. Retain two
                // exploratory alternatives when it is unreachable here.
                int move = replay && k < 4 ? target.Move : (start + k * 5) % 12;
                if (move >= 9 && (from.Fibers & (1 << (move % 3))) == 0)
                    move -= 9;
                parent.Factors.CopyTo(factors);
                parent.Support.CopyTo(support);
                int n = parent.Support.Length;
                if (!Repair(factors, support, ref n, s.P, move % 3, move is >= 6 and < 9, rng, move >= 9))
                    continue;
                if (move is >= 3 and < 6 && n > 0 &&
                    !Repair(factors, support, ref n, s.P, (move + rng.Next(1, 3)) % 3, false, rng))
                    continue;
                if (factors.SequenceEqual(parent.Factors))
                    continue;
                FlatteningRanks(support[..n], s.P, ranks);
                var to = Classify(support[..n], ranks);
                if (to.Trap)
                    continue;
                Edge edge = new(from, move, to);
                bool matched = replay && edge == target;
                bool novel = !plan.Edges.TryGetValue(edge, out var history);
                int value = -4 * n - ranks[0] - ranks[1] - ranks[2];
                if (matched)
                    value += 32;
                else if (novel)
                    value += replay ? 4 : 24;
                else
                    value += (int)(12 * history.Yield);
                if (n < plan.BestErrors)
                    value = 4096 - n;
                if (n != 0 && value <= best)
                    continue;
                best = value;
                factors.CopyTo(dst);
                trial = new(index, edge, n + 1, matched);
                if (n == 0)
                    break;
            }
            return trial.Size != 0;
        }

        // Moves 0..2 cancel a residual entry by changing A, B or C. Moves
        // 3..5 follow the first correction with one on a different leg.
        // Moves 6..8 open a missing coordinate on a second leg before
        // correcting the first. This reaches pivots invisible to a linear edit.
        // Moves 9..11 eliminate the entire occupied fiber in one product.
        internal static bool Repair(Span<byte> factors, Span<int> support, ref int n,
            int p, int axis, bool bridge, Random rng, bool fiber = false)
        {
            int item = support[rng.Next(n)];
            int id = item >> 8, error = item & 255;
            int b = (axis + 1) % 3, c = (axis + 2) % 3;
            if (bridge && rng.Next(2) == 0)
                (b, c) = (c, b);
            int i = axis * 16 + ((id >> (8 - 4 * axis)) & 15);
            int j = b * 16 + ((id >> (8 - 4 * b)) & 15);
            int k = c * 16 + ((id >> (8 - 4 * c)) & 15);
            int terms = factors.Length / Width;
            int start = rng.Next(terms), winner = -1, best = int.MaxValue;
            int jitter = rng.Next(2) == 0 ? 4 : 24;
            for (int t = 0; t < terms; t++)
            {
                int offset = ((start + t) % terms) * Width;
                var product = factors.Slice(offset, Width);
                if (product[k] == 0 || (product[j] == 0) != bridge)
                    continue;
                int size = 16 - product.Slice(16 * b, 16).Count((byte)0);
                if (bridge)
                    size += 17 - product.Slice(16 * axis, 16).Count((byte)0);
                int cost = size * (16 - product.Slice(16 * c, 16).Count((byte)0)) + rng.Next(jitter);
                if (cost >= best)
                    continue;
                winner = offset;
                best = cost;
            }
            if (winner < 0)
                return false;
            var term = factors.Slice(winner, Width);
            int[] inv = InverseFor(p);
            if (fiber)
            {
                int shift = 8 - 4 * axis;
                int scale = inv[term[j] * term[k] % p];
                Span<int> edits = stackalloc int[16];
                int count = 0;
                foreach (int packed in support[..n])
                    if ((((packed >> 8) ^ id) & ~(15 << shift)) == 0)
                        edits[count++] = packed;
                if (count < 2)
                    return false;
                foreach (int packed in edits[..count])
                {
                    int pos = 16 * axis + ((packed >> (8 + shift)) & 15);
                    if (!Change(term, pos, (packed & 255) * scale % p, support, ref n, p))
                        return false;
                }
                return true;
            }
            if (bridge && !Change(term, j, rng.Next(1, p), support, ref n, p))
                return false;
            int delta = error * inv[term[j] * term[k] % p] % p;
            if (bridge)
                delta = Mod(delta - term[i], p);
            return delta == 0 || Change(term, i, delta, support, ref n, p);
        }

        // Subtract the exact change in this product from the sparse residual.
        // Applying changes in order includes cross terms on repeated products.
        // An over-capacity trial is discarded with its private factor copy.
        private static bool Change(Span<byte> term, int pos, int delta, Span<int> support, ref int n, int p)
        {
            int axis = pos / 16;
            term[pos] = (byte)((term[pos] + delta) % p);
            if (term[pos] == 0 && !term.Slice(16 * axis, 16).ContainsAnyExcept((byte)0))
                return false;
            var b = term.Slice(16 * ((axis + 1) % 3), 16);
            var c = term.Slice(16 * ((axis + 2) % 3), 16);
            for (int j = 0; j < 16; j++)
            {
                if (b[j] == 0)
                    continue;
                for (int k = 0; k < 16; k++)
                {
                    if (c[k] == 0)
                        continue;
                    int id = Index47(axis, pos & 15, 16 * j + k);
                    int at = 0;
                    while (at < n && (support[at] >> 8) != id)
                        at++;
                    int before = at < n ? support[at] & 255 : 0;
                    int value = (before + (p - delta) * b[j] * c[k]) % p;
                    if (value == 0)
                        support[at] = support[--n];
                    else
                    {
                        if (at == n)
                        {
                            if (n == support.Length)
                                return false;
                            n++;
                        }
                        support[at] = (id << 8) | value;
                    }
                }
            }
            return true;
        }
    }
}
