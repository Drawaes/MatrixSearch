using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        public sealed record SupportStep(int Axis, ulong Mask, int Pivot, bool Collapse = false);
        public sealed class SupportStats
        {
            public long Roots49 { get; set; }
            public long Retried49 { get; set; }
            public long Exchanges49 { get; set; }
            public long Masks49 { get; set; }
            public long MasksAbove49 { get; set; }
            public long Trials { get; set; }
            public long Dependencies { get; set; }
            public long VerifiedStarts { get; set; }
            public long Starts49 { get; set; }
            public long Exchanges { get; set; }
            public long Drops { get; set; }
            public long Returns49 { get; set; }
            public long Distinct49 { get; set; }
            public long Drops49To48 { get; set; }
            public long Below49 { get; set; }
            public long Accepted48 { get; set; }
            public double CpuMs { get; set; }
        }

        public SupportStats SupportSearch { get; set; } = new();
        public Queue<SquareStart> SupportDrops { get; set; } = [];

        // K is the pair of legs opposite Axis. Replace K_p by the rank-one
        // sum K*mask and XOR the old free leg of p into the other members.
        // For a kernel vector the replacement vanishes. Reconstruct both
        // factors during replay without depending on support enumeration.
        internal static ulong[] ApplySupport(ulong[] terms, SupportStep step)
        {
            var (axis, mask, pivot, collapse) = step;
            if ((uint)axis >= 3 || (uint)pivot >= terms.Length || (mask >> terms.Length) != 0 ||
                (mask & (1UL << pivot)) == 0 || BitOperations.PopCount(mask) < 2)
                throw new InvalidDataException("Invalid support pivot");
            int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
            Span<ushort> rows = stackalloc ushort[16];
            rows.Clear();
            ulong[] result = (ulong[])terms.Clone();
            ulong free = terms[pivot] & Leg(axis);
            for (ulong bits = mask; bits != 0; bits &= bits - 1)
            {
                int i = BitOperations.TrailingZeroCount(bits);
                ulong x = terms[i];
                for (uint u = (ushort)(x >> b); u != 0; u &= u - 1)
                    rows[BitOperations.TrailingZeroCount(u)] ^= (ushort)(x >> c);
                result[i] ^= free;
            }
            ulong left = 0, right = 0;
            for (int i = 0; i < 16; i++)
            {
                if (rows[i] == 0)
                    continue;
                if (right != 0 && rows[i] != right)
                    throw new InvalidDataException("Support rank exceeds one");
                left |= 1UL << i;
                right = rows[i];
            }
            if (collapse != (left == 0))
                throw new InvalidDataException("Support rank mismatch");
            result[pivot] = collapse ? 0 : free | (left << b) | (right << c);
            int n = 0;
            foreach (ulong x in result)
                if ((x & Leg(axis)) != 0)
                    result[n++] = x;
            return n == terms.Length ? result : result[..n];
        }

        // Search different orientations after each exchange. Check every
        // trial for a kernel in all three pair matrices before choosing a
        // continuation, including candidates off the selected path.
        internal (ulong[] Terms, SupportStep[] Path) SearchSupports(ulong[] root, Random random,
            Action<ulong[], SupportStep[]> drop)
        {
            var search = new DependencySearch(2);
            var seen = new HashSet<string>();
            static string Identity(ulong[] t)
            {
                Span<ulong> sorted = stackalloc ulong[t.Length];
                t.CopyTo(sorted);
                sorted.Sort();
                return Convert.ToBase64String(MemoryMarshal.AsBytes(sorted));
            }

            static ulong RelationMask(Relation relation)
            {
                ulong mask = 0;
                for (int i = 0; i < relation.Coefficients.Length; i++)
                    mask |= (ulong)relation.Coefficients[i] << i;
                return mask;
            }

            // Follow one further kernel pivot at each lower rank. Stop at
            // the lift threshold. Every intermediate has its own proof.
            void Descend(int previous, ulong[] lower, SupportStep[] proof)
            {
                while (seen.Add(Identity(lower)))
                {
                    drop(lower, proof);
                    if (previous == 49 && lower.Length == 48)
                        SupportSearch.Drops49To48++;
                    if (lower.Length <= 47)
                        break;
                    var analysis = search.Analyze(RankBinary.Expand(lower), false);
                    if (analysis.Relations.Count == 0)
                        break;
                    SupportSearch.Dependencies++;
                    var relation = analysis.Relations[0];
                    ulong mask = RelationMask(relation);
                    var finish = new SupportStep(relation.Axis, mask, BitOperations.TrailingZeroCount(mask), true);
                    previous = lower.Length;
                    lower = ApplySupport(lower, finish);
                    proof = [.. proof, finish];
                }
            }

            seen.Add(Identity(root));
            ulong[] terms = root;
            List<SupportStep> path = [];
            for (int round = 0; round < 4; round++)
            {
                List<SupportStep> choices = [];
                for (int axis = 0; axis < 3; axis++)
                {
                    var masks = ExactSupports.Find(terms, axis);
                    if (terms.Length == 49)
                        SupportSearch.Masks49 += masks.Length;
                    else
                        SupportSearch.MasksAbove49 += masks.Length;
                    foreach (ulong mask in masks)
                        for (ulong bits = mask; bits != 0; bits &= bits - 1)
                            choices.Add(new(axis, mask, BitOperations.TrailingZeroCount(bits)));
                }
                random.Shuffle(CollectionsMarshal.AsSpan(choices));
                SupportStep? best = null;
                ulong[]? next = null;
                int high = int.MinValue;
                foreach (var step in choices.Take(32))
                {
                    var trial = ApplySupport(terms, step);
                    SupportSearch.Trials++;
                    if (trial.Length < root.Length)
                    {
                        Descend(terms.Length, trial, [.. path, step]);
                        continue;
                    }
                    if (!seen.Add(Identity(trial)))
                        continue;
                    var analysis = search.Analyze(RankBinary.Expand(trial), false);
                    foreach (var relation in analysis.Relations)
                    {
                        SupportSearch.Dependencies++;
                        ulong mask = RelationMask(relation);
                        for (ulong bits = mask; bits != 0; bits &= bits - 1)
                        {
                            var finish = new SupportStep(relation.Axis, mask, BitOperations.TrailingZeroCount(bits), true);
                            var lower = ApplySupport(trial, finish);
                            Descend(trial.Length, lower, [.. path, step, finish]);
                        }
                    }
                    int score = 4 * BitOperations.PopCount(step.Mask) - analysis.Distance +
                        (path.Count != 0 && path[^1].Axis != step.Axis ? 3 : 0);
                    if (score > high)
                        (high, best, next) = (score, step, trial);
                }
                if (best == null || next == null)
                    break;
                terms = next;
                path.Add(best);
            }
            return (terms, [.. path]);
        }

        private void RecordSupportDrop(SquareStart proof, ulong[] terms)
        {
            int[] f = RankBinary.Expand(terms);
            if (!ReplaySupportPath(proof).SequenceEqual(terms))
                throw new InvalidDataException("Support drop replay");
            Verify(f, 2, 1);
            SupportSearch.Drops++;
            if (terms.Length == 49)
                SupportSearch.Returns49++;
            if (terms.Length < 49)
            {
                SupportSearch.Below49++;
                Minimum = Math.Min(Minimum, terms.Length);
                if (terms.Length == 48)
                {
                    var sample = new Parent(Array.ConvertAll(f, x => (byte)x), 0, null);
                    KeepIndependentReturns([sample], new SourceStats(), _ => SupportSearch.Accepted48++, block: false);
                }
                else
                    Inspect(Pack(f), 2, 1, -1, observed: []);
            }
            while (SupportDrops.Count >= 16)
                SupportDrops.Dequeue();
            SupportDrops.Enqueue(proof);
        }

        // A rigid rank-49 root can have no eligible masks. Search again
        // after the aligned ascent, and revisit a distinct return at 49
        // before applying the ordinary launch plan.
        private SquareStart PrepareSupportStart(SquareStart root, ulong[] terms, Random random, int depth)
        {
            long begin = Stopwatch.GetTimestamp();
            SupportSearch.Roots49++;
            var direct = SearchSupports(terms, random, (t, path) =>
                RecordSupportDrop(root with { Before = path }, t));
            int exchanges49 = direct.Path.Length;
            var start = AlignSquare(root with { Before = direct.Path }, direct.Terms, random, depth, out var raised);
            if (direct.Path.Length == 0)
            {
                (ulong[] Terms, SupportStep[] Path)? returned = null;
                var ascent = SearchSupports(raised, random, (t, path) =>
                {
                    RecordSupportDrop(start with { After = path }, t);
                    if (t.Length != 49 || t.Order().SequenceEqual(terms.Order()))
                        return;
                    SupportSearch.Distinct49++;
                    returned ??= (t, path);
                });
                if (returned is { } child)
                {
                    SupportSearch.Retried49++;
                    var via = root with { Warm = start.Moves, Before = child.Path };
                    var retry = SearchSupports(child.Terms, random, (t, path) =>
                        RecordSupportDrop(via with { Before = [.. child.Path, .. path] }, t));
                    exchanges49 = retry.Path.Length;
                    start = AlignSquare(via with { Before = [.. child.Path, .. retry.Path] },
                        retry.Terms, random, depth, out raised);
                }
                else
                {
                    start = start with { After = ascent.Path };
                    raised = ascent.Terms;
                }
            }
            if (!ReplaySupportPath(start).SequenceEqual(raised))
                throw new InvalidDataException("Support start replay");
            Verify(RankBinary.Expand(raised), 2, 1);
            int exchanges = (start.Before?.Count(s => !s.Collapse) ?? 0) + (start.After?.Length ?? 0);
            if (exchanges != 0)
            {
                SupportSearch.VerifiedStarts++;
                SupportSearch.Exchanges += exchanges;
                SupportSearch.Exchanges49 += exchanges49;
                if (exchanges49 != 0)
                    SupportSearch.Starts49++;
            }
            SupportSearch.CpuMs += Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
            return start;
        }
    }
}
