internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        public sealed record Alignment(int I, int J, int Axis, int Second, int Witness);
        public sealed record SquareStart(int Seed, bool Uniform, Alignment[] Moves,
            SupportStep[]? Before = null, SupportStep[]? After = null, Alignment[]? Warm = null);
        internal readonly record struct SquarePlan(int Exchanges, int Ceiling, bool Delay)
        {
            // Cross both depths and both policies with each ceiling over
            // twelve fresh batches, independently of the route's pool turns.
            public static SquarePlan For(long pass) =>
                new(1 + (int)(pass % 2), 53 + (int)(pass % 3), pass % 4 < 2);

            public string Name => $"Strassen{Exchanges}{(Delay ? "Delayed" : "Standard")}";
        }

        internal static ulong Leg(int axis) => 65535UL << (16 * axis);

        // Replace x,y by (A+D)BC, D(E+B)F, DB(C+F). The first new
        // product shares its changed leg with a third surviving product.
        private static (ulong X, ulong Y, ulong Z) ExpandedPair(ulong x, ulong y, int a, int b)
        {
            ulong ma = Leg(a), mb = Leg(b), mc = Leg(3 - a - b);
            return (x ^ (y & ma), y ^ (x & mb), (y & ma) | (x & mb) | ((x ^ y) & mc));
        }

        internal static bool PairMerge(ulong x, ulong y)
        {
            ulong d = x ^ y;
            int common = (d & Leg(0)) == 0 ? 1 : 0;
            if ((d & Leg(1)) == 0)
                common++;
            if ((d & Leg(2)) == 0)
                common++;
            return common >= 2;
        }

        internal static Alignment ChooseAlignment(ulong[] terms, Random random, Alignment? first)
        {
            // Enumerate real alignments rather than accepting a random
            // unaligned split after a fixed number of failed trials.
            Alignment? choice = null;
            int best = -1, ties = 0;
            for (int a = 0; a < 3; a++)
            {
                ulong mask = Leg(a);
                for (int i = 0; i < terms.Length; i++)
                    for (int j = 0; j < terms.Length; j++)
                    {
                        ulong delta = (terms[i] ^ terms[j]) & mask;
                        if (delta == 0 || ((terms[i] ^ terms[j]) & Leg((a + 1) % 3)) == 0 ||
                            ((terms[i] ^ terms[j]) & Leg((a + 2) % 3)) == 0)
                            continue;
                        int witness = 0;
                        while (witness < terms.Length && (terms[witness] & mask) != delta)
                            witness++;
                        if (witness == terms.Length)
                            continue;
                        for (int b = 0; b < 3; b++)
                        {
                            if (b == a)
                                continue;
                            var (x, y, z) = ExpandedPair(terms[i], terms[j], a, b);
                            // Prefer links between different outer products and
                            // a second exchange touching the first neighborhood.
                            int score = i / 7 == j / 7 ? 0 : 1;
                            if (first != null && (i == first.I || i == first.J || i == 49 ||
                                j == first.I || j == first.J || j == 49 || witness == first.I ||
                                witness == first.J || witness == 49))
                                score += 2;
                            if (score < best)
                                continue;
                            bool clean = true;
                            for (int k = 0; k < terms.Length; k++)
                            {
                                if (k == i || k == j)
                                    continue;
                                ulong t = terms[k];
                                if (PairMerge(x, t) || PairMerge(y, t) || PairMerge(z, t))
                                {
                                    clean = false;
                                    break;
                                }
                            }
                            if (!clean)
                                continue;
                            if (score > best)
                            {
                                best = score;
                                ties = 0;
                            }
                            if (random.Next(++ties) == 0)
                                choice = new(i, j, a, b, witness);
                        }
                    }
            }
            return choice ?? throw new InvalidDataException("No aligned Strassen exchange");
        }

        internal static ulong[] ApplyAlignment(ulong[] terms, Alignment move)
        {
            var (i, j, a, b, k) = move;
            if ((uint)i >= terms.Length || (uint)j >= terms.Length || (uint)k >= terms.Length ||
                i == j || i == k || j == k || (uint)a >= 3 || (uint)b >= 3 || a == b ||
                ((terms[i] ^ terms[j] ^ terms[k]) & Leg(a)) != 0)
                throw new InvalidDataException("Invalid Strassen exchange witness");
            var (x, y, z) = ExpandedPair(terms[i], terms[j], a, b);
            ulong[] next = [.. terms, z];
            next[i] = x;
            next[j] = y;
            return next;
        }

        private static ulong[] SquareRoot(int seed, bool uniform) =>
            RankBinary.Pack(Array.ConvertAll(Square(new Random(seed), uniform), x => x & 1));

        internal static ulong[] ReplaySupportPath(SquareStart start)
        {
            var terms = SquareRoot(start.Seed, start.Uniform);
            foreach (var split in start.Warm ?? [])
                terms = ApplyAlignment(terms, split);
            foreach (var step in start.Before ?? [])
                terms = ApplySupport(terms, step);
            if (start.Moves.Length != 0 && terms.Length != 49)
                throw new InvalidDataException("Invalid prelaunch rank");
            foreach (var move in start.Moves)
                terms = ApplyAlignment(terms, move);
            foreach (var step in start.After ?? [])
                terms = ApplySupport(terms, step);
            return terms;
        }

        internal static int[] ReplaySquare(SquareStart start)
        {
            if (start.Moves.Length is < 1 or > 2 || start.Warm?.Length > 2)
                throw new InvalidDataException("Invalid Strassen exchange count");
            var terms = ReplaySupportPath(start);
            if (terms.Length != 49 + start.Moves.Length)
                throw new InvalidDataException("Invalid Strassen launch rank");
            return RankBinary.Expand(terms);
        }

        private static SquareStart AlignSquare(SquareStart root, ulong[] terms, Random random, int depth, out ulong[] raised)
        {
            var moves = new Alignment[depth];
            for (int j = 0; j < depth; j++)
            {
                moves[j] = ChooseAlignment(terms, random, j == 0 ? null : moves[0]);
                terms = ApplyAlignment(terms, moves[j]);
            }
            raised = terms;
            return root with { Moves = moves };
        }

        internal int[][] PrepareSquares(int count, Random random, SquarePlan plan, out SquareStart[] starts)
        {
            int size = Math.Min(count, 16);
            starts = new SquareStart[size];
            int[][] inputs = new int[size][];
            for (int i = 0; i < size; i++)
            {
                int seed = random.Next();
                var terms = SquareRoot(seed, i == 0);
                var root = new SquareStart(seed, i == 0, []);
                // Bound CPU enumeration independently of GPU lane count.
                if (i < 2)
                {
                    starts[i] = PrepareSupportStart(root, terms, random, plan.Exchanges);
                    inputs[i] = ReplaySquare(starts[i]);
                }
                else
                {
                    starts[i] = AlignSquare(root, terms, random, plan.Exchanges, out var raised);
                    inputs[i] = RankBinary.Expand(raised);
                }
                Aligned += plan.Exchanges;
                Exchanges += plan.Exchanges;
            }
            return inputs;
        }
    }
}
