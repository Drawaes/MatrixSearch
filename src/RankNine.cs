using System.Buffers.Binary;

internal static partial class RankGpu
{
    internal sealed record NineRun(ExactRun State, long Nonminimal = 0, long BasicPass = 0, long Batches = 0, long Skipped = 0, int[]? Revisit = null);
    private static partial class Pencils
    {
        internal const int NineCount = 1114992;
        const string NineHash = "7EC5601FE0D6552066EBC6F73868DD90ECCA435E0E49B63FFD9E100989122327";
        const int NineStride = 42;
        static readonly Lazy<byte[]> nines = new(() => SolverTables.ReadBrotli("RankNine.br", NineHash, stream =>
        {
            Span<byte> count = stackalloc byte[4];
            stream.ReadExactly(count);
            if (BinaryPrimitives.ReadInt32LittleEndian(count) != NineCount)
                throw new InvalidDataException("Nine-product count");
            byte[] packed = GC.AllocateUninitializedArray<byte>(NineCount * NineStride);
            stream.ReadExactly(packed);
            return packed;
        }));
        static readonly Lazy<Dictionary<int, Restriction>> nineCharts = new(() => ListFor(3).Cases.ToDictionary(t => t.Index));

        static (Restriction Item, int[] Factors, bool Extra) NineAt(int cursor)
        {
            var row = nines.Value.AsSpan(cursor * NineStride, NineStride);
            int id = BinaryPrimitives.ReadUInt16LittleEndian(row);
            var original = nineCharts.Value[id];
            int[] f = new int[360];
            for (int i = 0; i < 9; i++)
            {
                uint x = BinaryPrimitives.ReadUInt32LittleEndian(row[(6 + 4 * i)..]);
                for (int j = 0; j < 19; j++, x /= 3)
                    f[24 * i + (j < 3 ? j : j + 5)] = (int)(x % 3);
                if (x != 0 || Leg(f, i, 0) == 0 || Leg(f, i, 1) == 0 || Leg(f, i, 2) == 0)
                    throw new InvalidDataException("Malformed nine-product seed");
            }
            return (new(original.Map with { Visible = 9 }, 3, cursor, []), f, original.Map.Visible < 9);
        }

        internal static int[]? NineRound(ref CorePlan plan, ref CoreArm arm, Random rng, int count)
        {
            var run = plan.Nine ?? new(new(NineHash));
            var s = run.State;
            int[]? proof = null;
            for (int trial = 0; trial < 4 && s.Cursor < NineCount && proof == null; trial++)
            {
                // Equal spans have identical rank minima. Only propagate
                // code rejections. A failed fit never excludes another basis.
                var row = nines.Value.AsSpan(s.Cursor * NineStride, NineStride);
                int first = BinaryPrimitives.ReadInt32LittleEndian(row[2..]);
                if ((uint)first > (uint)s.Cursor)
                    throw new InvalidDataException("Bad span reference");
                if (first < s.Cursor && Array.BinarySearch(run.Revisit ?? [], first) < 0)
                {
                    int id = BinaryPrimitives.ReadUInt16LittleEndian(row);
                    run = run with { Skipped = run.Skipped + 1, Nonminimal = run.Nonminimal + (nineCharts.Value[id].Map.Visible < 9 ? 1 : 0) };
                    s = s with { Cursor = s.Cursor + 1 };
                    continue;
                }
                var (item, f, extra) = NineAt(s.Cursor);
                var target = Tensor(MapTerms(FieldControl(3), item.Map, false));
                if (!Tensor(f).AsSpan(0, 192).SequenceEqual(target.AsSpan(0, 192)))
                    throw new InvalidDataException($"Unsolved restriction {s.Cursor}");
                var data = ContractInput(target, 3, 9);
                var scores = Screen(data, f, 3, 9);
                bool kernel = scores.Any(x => x < 65536);
                var good = contractions[1].Where((_, i) => scores[i] >> 16 <= 2).ToArray();
                int rank = Reduce(good, new int[8]);
                int pair = !kernel && rank == 5 && !scores.Any(x => x < 131072) ? Compatible(good, 5) : 1;
                bool basic = kernel || rank == 5 && pair >= 0;
                long rejected = s.CodeRejected;
                bool fit = Admissible(ref s, item, target, data, f, scores, basic, null, null);
                if (first == s.Cursor && s.CodeRejected == rejected)
                    run = run with { Revisit = [.. run.Revisit ?? [], first] };
                if (fit)
                    proof = FitRestriction(item, target, data, scores, f, rng, count, ref s, ref arm);
                run = run with { Nonminimal = run.Nonminimal + (extra ? 1 : 0), BasicPass = run.BasicPass + (basic ? 1 : 0) };
                s = s with
                {
                    Cursor = s.Cursor + 1,
                    Directions = s.Directions + 121,
                    Combinations = s.Combinations + 121L * 19683,
                    BestSpan = Math.Max(s.BestSpan, rank),
                    BestLines = Math.Max(s.BestLines, good.Length),
                    PairRejected = s.PairRejected + (pair < 0 ? 1 : 0),
                    Kernel = s.Kernel + (kernel ? 1 : 0),
                    Viable = s.Viable + (fit ? 1 : 0)
                };
            }
            plan = plan with { Nine = run with { State = s, Batches = run.Batches + 1 } };
            return proof;
        }
        internal static void ValidateNine(NineRun? run, CoreArm arm)
        {
            if (run == null)
            {
                if (arm.Visits != 0)
                    throw new InvalidDataException("Missing nine-product cursor");
                return;
            }
            var s = run.State;
            ValidateScreen(s);
            if (s.Digest != NineHash || s.Cursor < 0 || s.Cursor > NineCount || s.Cursor != s.CodeChecks + run.Skipped || run.Skipped < 0 ||
                s.CodeRejected + s.BasicRejected + s.JointRejected + s.Viable != s.CodeChecks ||
                s.Directions != 121L * s.CodeChecks || s.Combinations != s.Directions * 19683 ||
                run.Revisit?.Any(t => t < 0 || t >= s.Cursor) == true || run.Nonminimal < 0 || run.Nonminimal > s.Cursor || run.Batches != arm.Visits ||
                run.BasicPass < s.Viable || run.BasicPass > s.Cursor || s.Hits < s.Lifts)
                throw new InvalidDataException("Invalid nine-product state");
        }
        internal static object NineSummary(NineRun? run)
        {
            var s = run?.State ?? new ExactRun(NineHash);
            return new
            {
                s.Digest,
                s.Cursor,
                total = NineCount,
                complete = s.Cursor == NineCount,
                spanSkips = run?.Skipped ?? 0,
                spans = 437780,
                revisit = run?.Revisit?.Length ?? 0,
                nonminimal = run?.Nonminimal ?? 0,
                basicPass = run?.BasicPass ?? 0,
                s.Directions,
                s.Combinations,
                s.Kernel,
                s.BestSpan,
                s.BestLines,
                s.CodeChecks,
                s.CodeRejected,
                s.BasicRejected,
                s.Rechecked,
                s.JointRejected,
                s.JointUnknown,
                s.Viable,
                s.Checked,
                s.Errors,
                s.OriginalErrors,
                s.Hits,
                s.Lifts
            };
        }
    }
}
