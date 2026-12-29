using System.Numerics;

internal static partial class RankGpu
{
    internal sealed record PencilQueue(int Chart = 0, int Match = 0, long Basis = 0, int[]? Digits = null,
        long Completed = 0, long Eliminated = 0, long Screened = 0, long Branches = 0, long Cuts = 0, long Survivors = 0);
    private static partial class Pencils
    {
        static readonly int[] ex2 = Enumerable.Range(0, 64).Where(u => BitOperations.PopCount((uint)u) == 2).ToArray();
        static readonly int[] ex3 = Enumerable.Range(0, 64).Where(u => BitOperations.PopCount((uint)u) == 3).ToArray();
        static int Wedge(int[][] m, int dropRows = 0, int dropCols = 0)
        {
            var rows = Enumerable.Range(0, 160).Select(_ => new int[120]).ToArray();
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 15; j++)
                {
                    if ((ex2[j] & (1 << i)) != 0)
                        continue;
                    int r = Array.IndexOf(ex3, ex2[j] | (1 << i)), sg = 1 - 2 * (BitOperations.PopCount((uint)(ex2[j] >> i)) & 1);
                    for (int a = 0; a < 8; a++)
                        if ((dropRows & (1 << a)) == 0)
                            for (int b = 0; b < 8; b++)
                                if ((dropCols & (1 << b)) == 0)
                                    rows[r * 8 + a][j * 8 + b] = sg * At(m[i][a], b);
                }
            var rank = new Ternary(120);
            foreach (var row in rows)
                if (rank.Add(row) && rank.Rank > 70)
                    break;
            return rank.Rank;
        }

        // For every unassigned diagonal delete either its row or its column.
        // Each of seven simple products contributes at most ten to this rank.
        static bool Projected(int[][] m, int free)
        {
            for (int rows = free; ; rows = (rows - 1) & free)
            {
                if (Wedge(m, rows, free ^ rows) > 70)
                    return false;
                if (rows == 0)
                    return true;
            }
        }

        sealed record Bases(int First, Term[][] Choices);
        sealed record Prepared(int Chart, int Match, Bases[] Blocks, long Total);
        static Prepared? prepared;

        // The V lines are normalized. Ordering the chosen pairs removes all
        // column permutations within an eigenspace. Orthogonality fixes W.
        static Term[][] EnumerateBases(Term[] terms, int width)
        {
            List<Term[]> result = [];
            Term[] chosen = new Term[width];
            void Visit(int start, int depth)
            {
                if (depth == width)
                {
                    result.Add(chosen.ToArray());
                    return;
                }
                for (int i = start; i <= terms.Length - width + depth; i++)
                {
                    var t = terms[i];
                    int j = 0;
                    while (j < depth && Dot(t.V, chosen[j].W) == 0 && Dot(t.W, chosen[j].V) == 0)
                        j++;
                    if (j != depth)
                        continue;
                    chosen[depth] = t;
                    Visit(i + 1, depth + 1);
                }
            }
            Visit(0, 0);
            return result.ToArray();
        }

        static Prepared Prepare(int index, int match)
        {
            var c = charts[index].Value;
            var options = Options(c, c.Matches[match]);
            if (options.Length == 0)
                return new(index, match, [], 0);
            var blocks = c.Labels.GroupBy(v => v).Select((g, i) => new Bases(Array.IndexOf(c.Labels, g.Key),
                EnumerateBases(options[i], g.Count()))).OrderByDescending(b => b.Choices.Length).ToArray();
            long total = blocks.Aggregate(1L, (n, b) => checked(n * b.Choices.Length));
            return new(index, match, blocks, total);
        }

        static bool Advance(int[] digits, int depth)
        {
            Array.Clear(digits, depth, digits.Length - depth);
            while (depth > 0)
            {
                if (++digits[--depth] < 729)
                    return true;
                digits[depth] = 0;
            }
            return false;
        }

        // Resume at the next mixed-radix tuple. A rejected prefix advances
        // over every suffix at once. No fingerprint participates in this cursor.
        static PencilQueue Traverse(PencilQueue q, Screens screens, List<int[]> batch)
        {
            var timer = System.Diagnostics.Stopwatch.StartNew();
            int budget = 96;
            while (q.Chart < charts.Length && budget-- > 0 && timer.ElapsedMilliseconds < 14 && batch.Count < 32)
            {
                var c = charts[q.Chart].Value;
                if (prepared == null || prepared.Chart != q.Chart || prepared.Match != q.Match)
                    prepared = Prepare(q.Chart, q.Match);
                var p = prepared;
                if (q.Basis >= p.Total)
                {
                    bool last = q.Match + 1 == c.Matches.Count;
                    q = q with
                    {
                        Chart = q.Chart + (last ? 1 : 0),
                        Match = last ? 0 : q.Match + 1,
                        Basis = 0,
                        Digits = null,
                        Completed = q.Completed + 1
                    };
                    continue;
                }
                Term[] basis = new Term[8];
                long stride = p.Total;
                foreach (var b in p.Blocks)
                {
                    stride /= b.Choices.Length;
                    b.Choices[q.Basis / stride % b.Choices.Length].CopyTo(basis, b.First);
                }
                var first = p.Blocks[0];
                long tail = p.Total / first.Choices.Length;
                if (q.Digits == null && q.Basis % tail == 0 &&
                    !PartialPossible(c, c.Matches[q.Match], basis, first.First, first.First + first.Choices[0].Length, screens))
                {
                    q = q with { Basis = q.Basis + tail, Eliminated = q.Eliminated + tail };
                    continue;
                }
                int[] slots = Enumerable.Range(0, 8).Where(i => basis[i].Free).ToArray();
                int free = slots.Sum(i => 1 << i);
                var m = DiagonalResidual(c, basis);
                if (q.Digits == null)
                {
                    q = q with { Screened = q.Screened + 1 };
                    screens.Full++;
                    if (!Filter(m, free).Pass || !Filter(m.Select(Transpose).ToArray(), free).Pass || !Projected(m, free))
                    {
                        screens.Rejected++;
                        q = q with { Basis = q.Basis + 1, Eliminated = q.Eliminated + 1 };
                        continue;
                    }
                }
                int[] digits = q.Digits?.ToArray() ?? new int[slots.Length];
                if (digits.Length != slots.Length)
                    throw new InvalidDataException("Pencil coefficient cursor mismatch");
                int depth = 0;
                bool possible = true;
                while (depth < slots.Length)
                {
                    int j = slots[depth], code = digits[depth++];
                    int v = small[code % 81] | (small[code / 81] << 4);
                    basis[j] = basis[j] with { Lambda = basis[j].Lambda | (v << 2), Free = false };
                    for (int k = 0; k < 6; k++)
                    {
                        int z = At(v, k);
                        if (z != 0)
                            m[k][j] = Plus(m[k][j], Neg(1 << (j + 8 * (z - 1))));
                    }
                    free ^= 1 << j;
                    q = q with { Branches = q.Branches + 1 };
                    if (!Projected(m, free) || free == 0 && (!Filter(m, 0).Pass || !Filter(m.Select(Transpose).ToArray(), 0).Pass))
                    {
                        q = q with { Cuts = q.Cuts + 1 };
                        possible = false;
                        break;
                    }
                }
                if (possible)
                {
                    batch.Add(Expose(c, basis));
                    q = q with { Survivors = q.Survivors + 1 };
                }
                q = Advance(digits, depth) ? q with { Digits = digits } : q with { Basis = q.Basis + 1, Digits = null };
            }
            return q;
        }
    }
}
