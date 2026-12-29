using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_support47")]
    private static unsafe partial int SupportKernel(byte* terms, int* directions, int* result);

    private static readonly int[] Projective8 = Enumerable.Range(1, 6560).Where(n =>
    {
        while (n % 3 == 0)
            n /= 3;
        return n % 3 == 1;
    }).ToArray();

    internal sealed record DirectionAudit(int Violations, int Gap, int Axis, int Id, int RankOne, int RankTwo, int RankThree, int RankFour);
    private static unsafe DirectionAudit AuditSupports(int[] terms)
    {
        if (terms.Length != 2256 || terms.Any(v => v < 0 || v > 2) || Projective8.Length != 3280)
            throw new InvalidDataException("Invalid ternary audit source");
        var input = Array.ConvertAll(terms, v => (byte)v);
        var result = new int[24];
        fixed (byte* f = input)
        fixed (int* d = Projective8, r = result)
        {
            int status = SupportKernel(f, d, r);
            if (status != 0)
                throw new InvalidOperationException("CUDA support audit failure " + status);
        }
        int axis = 0;
        for (int i = 8; i <= 16; i += 8)
            if (result[i] > result[axis * 8])
                axis = i / 8;
        int gap = result[axis * 8] >> 26, id = result[axis * 8] & 0x3ffffff;
        int Count(int rank) => result[rank] + result[8 + rank] + result[16 + rank];
        int one = Count(1), two = Count(2), three = Count(3), four = Count(4);
        var answer = new DirectionAudit(one + two + three + four, gap, axis, id, one, two, three, four);
        if ((answer.Violations == 0) != (gap == 0) || gap < 0 || gap > 16 || id >= 43046721)
            throw new InvalidDataException("Bad support witness");
        if (gap != 0)
        {
            int[] v = Contraction(id);
            var span = new ModularRows(4, 3);
            for (int j = 0; j < 16; j += 4)
                span.Add(v[j..(j + 4)]);
            if (4 * span.Count - Word(terms, axis, v).Count(z => z != 0) != gap)
                throw new InvalidDataException("Bad ternary contraction");
        }
        return answer;
    }
    private static int[] Contraction(int id)
    {
        int[] x = new int[16];
        for (int j = 0; j < 16; j++)
        {
            x[j] = id % 3;
            id /= 3;
        }
        return x;
    }
    private static int[] Word(int[] terms, int axis, int[] v)
    {
        int[] word = new int[47];
        for (int t = 0; t < 47; t++)
        {
            for (int i = 0; i < 16; i++)
                word[t] += v[i] * terms[48 * t + 16 * axis + i];
            word[t] %= 3;
        }
        return word;
    }
    // Add one active summand per missing unit. Prefer products with few
    // collateral changes and overlap on existing error entries.
    private static bool InjectSupport(int[] f, DirectionAudit audit, byte[] locked, Random rng)
    {
        int a = audit.Axis, b = (a + 1) % 3, c = (a + 2) % 3;
        int[] v = Contraction(audit.Id), word = Word(f, a, v);
        var err = FieldResidual(f, 3);
        int left = audit.Gap;
        if (left == 0)
            return false;
        var moves = new List<(int Cost, int T, int I, int D)>();
        for (int t = 0; t < 47; t++)
            if (word[t] == 0)
            {
                int best = int.MaxValue, pos = 0, add = 0, ties = 1;
                var row = ProductMatrix(f, t, a, 3);
                for (int j = 0; j < 16; j++)
                    if (v[j] != 0)
                        for (int d = 1; d <= 2; d++)
                        {
                            int cost = 0;
                            for (int k = 0; k < 256; k++)
                                if (row[k] != 0)
                                {
                                    int e = err[Index47(a, j, k)];
                                    cost += e == 0 ? 1 : e == d * row[k] % 3 ? -1 : 0;
                                }
                            if (cost < best)
                            {
                                best = cost;
                                pos = j;
                                add = d;
                                ties = 1;
                            }
                            else if (cost == best && rng.Next(++ties) == 0)
                            {
                                pos = j;
                                add = d;
                            }
                        }
                moves.Add((best, t, pos, add));
            }
        foreach (var m in moves.OrderBy(m => m.Cost + rng.Next(4)).Take(left))
        {
            int k = 48 * m.T + 16 * a;
            f[k + m.I] = (f[k + m.I] + m.D) % 3;
            // Only lock the support of the contraction. Other coordinates
            // of the leg and the other two factors remain free.
            for (int i = 0; i < 16; i++)
                if (v[i] != 0)
                    locked[k + i] = 1;
        }
        if (Word(f, a, v).Count(z => z != 0) != word.Count(z => z != 0) + left)
            throw new InvalidDataException("Missed support threshold");
        return true;
    }

    private static void TestSupports(int[] point)
    {
        foreach (int p in new[] { 3, 5, 7 })
        {
            var empty = RankSampleAudit.Measure(new int[2256], p, 2);
            if (empty.Gap <= 0 || empty.Failed != empty.Tested)
                throw new Exception("Missing zero word");
            int[] valid = new int[2256];
            for (int j = 0; j < 16; j++)
                valid[48 * j + j] = 1;
            var sparse = RankSampleAudit.Measure(valid, p, 2);
            if (sparse.Gap <= 0 || sparse.Failed == 0)
                throw new Exception("Missing sparse witness");
            if (p == 3 && RankSampleAudit.Measure(point[..2256], p, 4).Gap > 1)
                throw new Exception("Bad sampled deletion");
        }
        // Deleting one product from a verified formula can cost at most
        // one active term along any direction, including the triple probes.
        var control = Array.ConvertAll(CoreFixture.Value.Full, x => Mod(x * Reciprocal(4, 5), 5));
        if (control.Length != 2304 || FieldResidual(control, 5).Any(v => v != 0))
            throw new Exception("F5 audit control");
        foreach (int drop in new[] { 0, 17, 47 })
        {
            int[] shortForm = control.Where((_, i) => i / 48 != drop).ToArray();
            var stats = RankSampleAudit.Confirm(shortForm);
            var exhaustive = RankSampleAudit.Exhaust(shortForm, 5);
            if (!exhaustive.Complete || exhaustive.Gap > 1 || exhaustive.Failed < stats.Failed)
                throw new Exception($"F5 information sets {drop} {exhaustive} {stats}");
            if (stats.Tested == 0 || stats.Gap > 1 || stats != RankSampleAudit.Confirm(shortForm))
                throw new Exception("F5 deletion recheck");
        }
        var broken = RankSampleAudit.Confirm(new int[2256]);
        if (broken.Gap < 4 || broken.Failed != broken.Tested)
            throw new Exception("F5 failed to reject zero code");
        // Direct sum of 16 coordinate maps cannot pass a rank-one test.
        var z = new int[2256];
        for (int t = 0; t < 16; t++)
            for (int j = 0; j < 3; j++)
                z[t * 48 + j * 16 + t] = 1;
        // For an all-zero ternary code, all 3*21,523,360 directions fail.
        var none = AuditSupports(new int[2256]);
        if (none.Violations != 64570080 || none.RankOne != 4800 || none.RankTwo != 1216800 || none.Gap != 16)
            throw new Exception("Ternary spectrum count");
        var failed = AuditSupports(z);
        if (failed.Gap != 12 || !InjectSupport(z, failed, new byte[2256], new Random(712)))
            throw new Exception("Ternary activation");
        // Deleting a term of a known solution loses at most one active term.
        var one = AuditSupports(point[..2256]);
        var simple = RankSampleAudit.Exhaust(point[..2256], 3);
        if (!simple.Complete || simple.Gap != one.Gap || simple.Failed != one.Violations)
            throw new Exception($"F3 information sets {simple} {one}");
        if (RankSampleAudit.Exhaust(new int[2256], 5).Complete)
            throw new Exception("Singular code");
        if (one.Gap > 1)
            throw new Exception("Impossible deficit on rank-48 deletion");
        Console.WriteLine("Verified ternary contraction counts, activation and rank-48 deletion bound.");
    }
    internal sealed record RankWitness(int Axis, int Id);
    // A nonzero support does not ensure an independent contribution.
    // Re-evaluate both finalists on the same physical contractions.
    private static int RankPenalty(int[] terms, List<RankWitness> tests)
    {
        int[] e = FieldResidual(terms, 3);
        int[] wrong = Enumerable.Range(0, 4096).Where(i => e[i] != 0).ToArray();
        int cost = 0;
        var m = new int[256];
        foreach (var test in tests)
        {
            int a = test.Axis, b = (a + 1) % 3, c = (a + 2) % 3;
            var v = Contraction(test.Id);
            var span = new ModularRows(4, 3);
            for (int i = 0; i < 16; i += 4)
                span.Add(v[i..(i + 4)]);
            Array.Clear(m);
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 4; j++)
                    m[(i % 4 * 4 + j) * 16 + 4 * j + i / 4] = v[i];
            foreach (int t in wrong)
            {
                int j = (t >> (8 - 4 * b) & 15) * 16 + (t >> (8 - 4 * c) & 15);
                m[j] = (m[j] + 9 - v[t >> (8 - 4 * a) & 15] * e[t]) % 3;
            }
            cost += Math.Max(0, 4 * span.Count - MatrixRank47(m, 3));
        }
        return cost;
    }

    internal sealed record CompletionStats(long Tested = 0, long Compact = 0, long Complete = 0, long NewPoints = 0,
        long Returns48 = 0, long Reused = 0, long Hits = 0, long Lifts = 0, int Minimum = 100, int LargestDefect = 0, long Deferred = 0, long Distinct = 0, long Repeated = 0, long PriorCut = 0,
        long Expanded = 0, long ExpandedSolved = 0, long FromErrorPool = 0, long FromExposed = 0);
    private static int[]? CompleteDefect(ref CorePlan plan, FullEntry parent, Random rng, ref CompletionStats stats, ref string[] identities)
    {
        var p = parent.P;
        var solve = RankSmallTensor.Solve(FieldResidual(parent.Terms, p), p, rng);
        bool compact = RankSmallTensor.Fits(solve.Dimensions);
        if (compact && solve.Dimensions.Count(x => x > 3) >= 2)
            stats = stats with { Expanded = stats.Expanded + 1, ExpandedSolved = stats.ExpandedSolved + (solve.Terms != null ? 1 : 0) };
        stats = stats with
        {
            Tested = stats.Tested + 1,
            Compact = stats.Compact + (compact ? 1 : 0),
            Deferred = stats.Deferred + (compact && !solve.Complete ? 1 : 0)
        };
        if (solve.Terms == null)
            return null;
        int[] complete = [.. parent.Terms, .. solve.Terms];
        if (FieldResidual(complete, p).Any(v => v != 0))
            throw new Exception("Invalid completion");
        var reduced = RankSmallTensor.Compress(complete, p, rng);
        int rank = reduced.Length / 48;
        if (!HasProducts(reduced) || FieldResidual(reduced, p).Any(v => v != 0))
            throw new Exception("Invalid compression");
        stats = stats with
        {
            Complete = stats.Complete + 1,
            Minimum = Math.Min(stats.Minimum, rank),
            LargestDefect = Math.Max(stats.LargestDefect, solve.Terms.Length / 48),
            Returns48 = stats.Returns48 + (rank == 48 ? 1 : 0)
        };
        if (rank <= 47)
        {
            int[] input = new int[2256];
            reduced.CopyTo(input, 0);
            var proof = LiftField(rank == 47 ? input : FillProducts(input, p), p, out _);
            stats = stats with { Hits = stats.Hits + 1, Lifts = stats.Lifts + (proof != null ? 1 : 0) };
            return proof;
        }
        string id = CutTag(reduced, p, rank);
        if (identities.Contains(id))
        {
            stats = stats with { Repeated = stats.Repeated + 1 };
            return null;
        }
        identities = [.. identities, id];
        stats = stats with { Distinct = stats.Distinct + 1 };
        if (plan.Pivots.Cuts.Results.Contains(id))
        {
            stats = stats with { PriorCut = stats.PriorCut + 1 };
            return null;
        }
        if (rank > 52)
            return null;
        var walks = plan.Pivots.Pool.ToList();
        var same = walks.Where(t => t.P == p).ToArray();
        string tag = PivotKey(reduced, p);
        if (same.Any(t => t.Terms.Length == reduced.Length && PivotKey(t.Terms, p) == tag))
        {
            stats = stats with { Reused = stats.Reused + 1 };
            return null;
        }
        if (same.Length >= 8)
            walks.Remove(same.MaxBy(t => t.Terms.Length)!);
        walks.Add(new(p, reduced));
        plan = plan with { Pivots = plan.Pivots with { Pool = walks.ToArray() } };
        stats = stats with { NewPoints = stats.NewPoints + 1 };
        return null;
    }
}
