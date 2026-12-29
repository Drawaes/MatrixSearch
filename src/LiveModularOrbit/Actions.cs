internal static partial class RankGpu
{
    internal sealed partial class LiveModularOrbit
    {
        // Signed sectors in Discovery/Catalog order. Signs[g] is a bit per
        // output leg, or -1 outside the stabilizer. Reps index left cosets.
        internal sealed record Sector(int[] Reps, int[] Signs)
        {
            public int Size => Reps.Length;
        }

        private static readonly Sector[] Reflection =
        [
            new([0,1], [0,-1]), new([0], [0,0]), new([0], [0,6])
        ];

        private static readonly Sector[] Cyclic =
        [
            new([0,1,2], [0,-1,-1]), new([0], [0,0,0]), new([0], [0,5,6]),
            new([0], [0,6,3]), new([0], [0,3,5])
        ];

        private static readonly Sector[] Symmetric =
        [
            new([0,1,2,3,4,5], [0,-1,-1,-1,-1,-1]),
            new([0,2], [0,0,-1,0,-1,-1]), new([0,2], [0,5,-1,6,-1,-1]),
            new([0,2], [0,6,-1,3,-1,-1]), new([0,2], [0,3,-1,5,-1,-1]),
            new([0,1,3], [0,-1,0,-1,-1,-1]), new([0,1,3], [0,-1,6,-1,-1,-1]),
            new([0], [0,0,0,0,0,0]), new([0], [0,3,0,5,3,5]),
            new([0], [0,5,6,6,0,5]), new([0], [0,6,6,3,3,0])
        ];

        internal sealed class Field
        {
            internal readonly int P;
            internal readonly Sector[] Types;
            internal readonly int[] Inv;
            internal readonly int[][][] Maps;
            internal readonly int[][] FixedLegs;
            private readonly int[][] actions;
            private readonly int[][][] support;

            // Signed, one-based column images. The reflection transposes
            // all three matrices, exchanges B and C, then conjugates.
            internal Field(string name, int p, int[][]? subgroup = null, Sector[]? sectors = null)
            {
                P = p;
                Inv = Enumerable.Range(0, p).Select(i => i == 0 ? 0 : Reciprocal(i, p)).ToArray();
                int[] perm = name is "Skew" or "SkewS3" ? [-3, -4, 1, 2] : [1, -2, -3, 4];
                int[] identity = new int[48], cycle = new int[48], flip = new int[48];
                for (int i = 0; i < 48; i++)
                {
                    identity[i] = i + 1;
                    cycle[i] = (i + 16) % 48 + 1;
                    int r = perm[i % 4], c = perm[i % 16 / 4];
                    flip[i] = Math.Sign(r * c) * ((3 - i / 16) % 3 * 16 + (Math.Abs(r) - 1) * 4 + Math.Abs(c));
                }

                static int[] Compose(int[] a, int[] b) =>
                    Array.ConvertAll(b, i => Math.Sign(i) * a[Math.Abs(i) - 1]);

                // Catalog words for S3 are e, a, b, aa, ab, ba.
                Types = name == "Cycle" ? Cyclic : name.EndsWith("S3", StringComparison.Ordinal) ? Symmetric : Reflection;
                actions = Types == Cyclic ? [identity, cycle, Compose(cycle, cycle)]
                    : Types == Reflection ? [identity, flip]
                    : [identity, cycle, flip, Compose(cycle, cycle), Compose(cycle, flip), Compose(flip, cycle)];
                if (subgroup != null)
                {
                    actions = subgroup;
                    Types = sectors ?? throw new ArgumentNullException(nameof(sectors));
                }
                Maps = Types.Select(type => Enumerable.Range(0, 48).Select(i => Project(type, i)).ToArray()).ToArray();
                support = Array.ConvertAll(Maps, columns => Array.ConvertAll(columns, NonzeroIndices));
                FixedLegs = Types.Select(type => Enumerable.Range(0, 3).Where(leg =>
                    Enumerable.Range(0, actions.Length).All(g => type.Signs[g] < 0 ||
                        (Math.Abs(actions[g][16 * leg]) - 1) / 16 == leg)).ToArray()).ToArray();
            }

            private static int[] NonzeroIndices(int[] column)
            {
                var indices = new int[column.Length - column.AsSpan().Count(0)];
                int next = 0;
                for (int i = 0; i < column.Length; i++)
                    if (column[i] != 0)
                        indices[next++] = i;
                return indices;
            }

            internal bool HasColumn(int id, int column) => support[id][column].Length != 0;

            // A signed coordinate image touches at most one entry per group
            // element. Skip the zero coefficients in the expanded orbit map.
            internal void AddColumn(Span<int> factors, int id, int column, int scale)
            {
                var direction = Maps[id][column];
                foreach (int i in support[id][column])
                    factors[i] = (factors[i] + scale * direction[i]) % P;
            }

            private int[] Project(Sector type, int column)
            {
                int[] rep = new int[48];
                for (int g = 0; g < actions.Length; g++)
                {
                    if (type.Signs[g] < 0)
                        continue;
                    int image = actions[g][column], j = Math.Abs(image) - 1;
                    rep[j] += Math.Sign(image) * Sign(type.Signs[g], j);
                }
                return Images(type, rep);
            }

            private static int Sign(int mask, int i) => (mask & (1 << (i / 16))) == 0 ? 1 : -1;

            internal int[] Images(Sector type, int[] rep)
            {
                int[] f = new int[48 * type.Size];
                for (int t = 0; t < type.Size; t++)
                    for (int i = 0; i < 48; i++)
                    {
                        int image = actions[type.Reps[t]][i];
                        f[48 * t + Math.Abs(image) - 1] = Mod(Math.Sign(image) * rep[i], P);
                    }
                return f;
            }

            internal void Check(Block b)
            {
                if ((uint)b.Id >= Types.Length || b.Weight < 1 || b.Weight >= P ||
                    b.Factors.Length != 48 * Types[b.Id].Size || b.Factors.Any(v => v < 0 || v >= P))
                    throw new InvalidDataException("Invalid modular orbit block");
                var type = Types[b.Id];
                int[] f = b.Factors;
                if (!Valid(f) || !Images(type, f).AsSpan().SequenceEqual(f))
                    throw new InvalidDataException("Short or inconsistent modular orbit");
                for (int g = 0; g < actions.Length; g++)
                {
                    int mask = type.Signs[g];
                    if (mask < 0)
                        continue;
                    for (int i = 0; i < 48; i++)
                    {
                        int image = actions[g][i], j = Math.Abs(image) - 1;
                        if ((Math.Sign(image) * f[i] - Sign(mask, j) * f[j]) % P != 0)
                            throw new InvalidDataException("Wrong signed stabilizer");
                    }
                }
            }

            // A repeated product anywhere in a group orbit implies a collision
            // with its representative, up to leg scalings with product one.
            internal bool Valid(ReadOnlySpan<int> f)
            {
                Span<int> piv = stackalloc int[3];
                for (int j = 0; j < 3; j++)
                {
                    int i = f.Slice(16 * j, 16).IndexOfAnyExcept(0);
                    if (i < 0)
                        return false;
                    piv[j] = 16 * j + i;
                }
                for (int t = 48; t < f.Length; t += 48)
                {
                    int scale = 1;
                    for (int j = 0; j < 3; j++)
                    {
                        int d = f[t + piv[j]] * Inv[f[piv[j]]] % P;
                        if (d == 0)
                            goto different;
                        scale = scale * d % P;
                        for (int i = j * 16; i < (j + 1) * 16; i++)
                            if (f[t + i] != f[i] * d % P)
                                goto different;
                    }
                    if (scale == 1)
                        return false;
                different:
                    ;
                }
                return true;
            }

            internal Block Draw(int id, Random rng, int pivot = -1)
            {
                int[] f = new int[Maps[id][0].Length];
                DrawInto(id, rng, pivot, f);
                return new(id, f, 1);
            }

            internal void DrawInto(int id, Random rng, int pivot, Span<int> f)
            {
                for (int attempt = 0; attempt < 64; attempt++)
                {
                    if (attempt < 6 || attempt >= 12)
                        f.Clear();
                    bool dense = attempt >= 12;
                    for (int j = 0; j < (dense ? 48 : 3); j++)
                    {
                        int i = pivot >= 0 && attempt == 0 ? pivot >> (8 - 4 * j) & 15 : rng.Next(16);
                        int column = dense ? j : 16 * j + i;
                        int k = attempt == 0 ? 1 : rng.Next(dense ? 0 : 1, P);
                        AddColumn(f, id, column, k);
                    }
                    if (Valid(f))
                        return;
                }
                throw new InvalidOperationException("Could not sample a full modular orbit");
            }
        }
    }
}
