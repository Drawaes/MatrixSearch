using System.Numerics;

// Binary trace products (A,B,C) are arrows 1 -> 0, 2 -> 1, 0 -> 2.
// Signatures and partial matches only filter candidates. A positive answer
// always certifies the entire multiset, including multiplicities.
internal sealed class LiveEquivalence
{
    private readonly ulong[] terms;
    private readonly uint[] colors = new uint[6 * 16];
    private readonly ulong[] profiles = new ulong[6];
    internal string Signature { get; }

    // Each nibble is a column. Cache the action on all sixteen vectors and
    // the subspaces needed for point colors once for all descriptors.
    private readonly struct Matrix
    {
        private readonly ulong values;
        internal readonly ushort Transpose, Image, Kernel;
        internal readonly byte Rank;
        internal int Apply(int v) => (int)(values >> (4 * v) & 15);

        internal Matrix(int m)
        {
            ulong result = 0;
            int image = 1, kernel = 1;
            for (int v = 1; v < 16; v++)
            {
                int i = BitOperations.TrailingZeroCount(v);
                int prev = (int)(result >> (4 * (v & (v - 1))) & 15);
                int w = prev ^ (m >> (4 * i) & 15);
                result |= (ulong)w << (4 * v);
                image |= 1 << w;
                if (w == 0)
                    kernel |= 1 << v;
            }
            values = result;
            Image = (ushort)image;
            Kernel = (ushort)kernel;
            Rank = (byte)BitOperations.Log2((uint)BitOperations.PopCount((uint)image));
            int t = 0;
            for (int i = 0; i < 16; i++)
                t |= (m >> i & 1) << (i % 4 * 4 + i / 4);
            Transpose = (ushort)t;
        }
    }

    private static readonly Matrix[] Matrices = Enumerable.Range(0, 65536).Select(m => new Matrix(m)).ToArray();

    private static int Leg(ulong term, int a) => (int)(term >> (16 * a) & 65535);
    private static ulong Triple(int a, int b, int c) => (uint)a | ((ulong)b << 16) | ((ulong)c << 32);

    private static int Pack(ReadOnlySpan<int> f)
    {
        int bits = 0;
        for (int i = 0; i < 16; i++)
            bits |= f[i] << i;
        return Matrices[bits].Transpose;
    }

    private static ulong Mix(ulong x)
    {
        x = unchecked((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9UL);
        x = unchecked((x ^ (x >> 27)) * 0x94d049bb133111ebUL);
        return x ^ (x >> 31);
    }

    internal LiveEquivalence(int[] f)
    {
        ArgumentNullException.ThrowIfNull(f);
        if (f.Length is < 96 or > 3072 || f.Length % 48 != 0 || f.AsSpan().ContainsAnyExcept(0, 1))
            throw new ArgumentException("Expected 2 to 64 triples of binary 4x4 matrices.", nameof(f));

        terms = new ulong[f.Length / 48];
        ulong ranks = 0;
        bool full = true;
        for (int t = 0; t < terms.Length; t++)
        {
            var row = f.AsSpan(48 * t, 48);
            int a = Pack(row), b = Pack(row[16..]), c = Pack(row[32..]);
            terms[t] = Triple(a, b, c);
            // One digit per rank, independent of the order of the three legs.
            int code = (1 << (2 * Matrices[a].Rank)) + (1 << (2 * Matrices[b].Rank)) + (1 << (2 * Matrices[c].Rank));
            bool invertible = code == (3 << 8);
            full &= invertible;
            ulong weight = Mix((uint)code);
            ranks = unchecked(ranks + weight);
            for (int i = 0; i < 3; i++)
            {
                int next = (i + 1) % 3;
                ref readonly var m = ref Matrices[Leg(terms[t], i)];
                ref readonly var dual = ref Matrices[m.Transpose];
                // Image of A and kernel of C transform together by P.
                // Reflection swaps those roles for C^T and A^T at the dual vertex.
                Add(i, m.Image, unchecked((uint)weight));
                Add(next, m.Kernel, (uint)(weight >> 32));
                Add(3 + next, dual.Image, unchecked((uint)weight));
                Add(3 + i, dual.Kernel, (uint)(weight >> 32));
                if (invertible)
                {
                    int loop = Multiply(Leg(terms[t], i), Multiply(Leg(terms[t], next), Leg(terms[t], (i + 2) % 3)));
                    AddLoop(i, loop);
                    AddLoop(3 + i, Matrices[loop].Transpose);
                }
            }
        }
        terms.AsSpan().Sort();
        if (full)
            ColorDifferences();
        ulong points = 0;
        for (int v = 0; v < 6; v++)
        {
            ulong profile = 0;
            for (int j = 1; j < 16; j++)
                profile = unchecked(profile + Mix(colors[v * 16 + j]));
            profiles[v] = profile;
            points = unchecked(points + Mix(profile));
        }
        Signature = $"{terms.Length}-{ranks:X16}{points:X16}";
    }

    // Differences of corresponding arrows transform just like the arrows.
    // For full-rank families they can expose otherwise invisible subspaces.
    private void ColorDifferences()
    {
        for (int i = 0; i < terms.Length; i++)
        {
            if (i > 0 && terms[i] == terms[i - 1])
                continue;
            for (int j = 0; j < i; j++)
            {
                if (j > 0 && terms[j] == terms[j - 1])
                    continue;
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3;
                    ref readonly var m = ref Matrices[Leg(terms[i] ^ terms[j], a)];
                    ref readonly var dual = ref Matrices[m.Transpose];
                    Add(a, m.Image, 0x13a549fb);
                    Add(b, m.Kernel, 0x97e467fb);
                    Add(3 + b, dual.Image, 0x13a549fb);
                    Add(3 + a, dual.Kernel, 0x97e467fb);
                }
            }
        }
    }

    // Invertible triples have no proper kernel or image. The cycle ABC
    // transforms by conjugation, so each polynomial in ABC does too.
    private void AddLoop(int vertex, int loop)
    {
        const int identity = 0x8421;
        int square = Multiply(loop, loop);
        Add(vertex, Matrices[loop ^ identity].Kernel, 0x31245e63);
        Add(vertex, Matrices[loop ^ identity].Image, 0x8312bac1);
        Add(vertex, Matrices[square ^ identity].Kernel, 0xb3e06de7);
        Add(vertex, Matrices[square ^ loop ^ identity].Kernel, 0x3145da81);
    }

    private void Add(int vertex, int mask, uint weight)
    {
        for (mask &= ~1; mask != 0; mask &= mask - 1)
        {
            int i = vertex * 16 + BitOperations.TrailingZeroCount(mask);
            colors[i] = unchecked(colors[i] + weight);
        }
    }

    // False includes inconclusive searches. Only true allows a node to be pruned.
    internal bool Equivalent(LiveEquivalence other)
    {
        ArgumentNullException.ThrowIfNull(other);
        if (Signature != other.Signature)
            return false;
        if (terms.AsSpan().SequenceEqual(other.terms))
            return true;

        Span<ulong> oriented = stackalloc ulong[terms.Length];
        Span<int> choices = stackalloc int[48];
        for (int mode = 0; mode < 6; mode++)
        {
            // For target vertex j, use source mode+j or the dual of mode-j (mod 3).
            int a = mode, b = mode < 3 ? (mode + 1) % 3 : 3 + (mode + 2) % 3;
            int c = mode < 3 ? (mode + 2) % 3 : 3 + (mode + 1) % 3;
            if (!Options(a, other, 0, choices) || !Options(b, other, 1, choices) ||
                !Options(c, other, 2, choices))
                continue;
            for (int i = 0; i < terms.Length; i++)
            {
                ulong t = terms[i];
                oriented[i] = mode < 3 ? Triple(Leg(t, a), Leg(t, b), Leg(t, c)) :
                    Triple(Matrices[Leg(t, b - 3)].Transpose, Matrices[Leg(t, c - 3)].Transpose,
                        Matrices[Leg(t, a - 3)].Transpose);
            }
            if (Match(oriented, other.terms, choices))
                return true;
        }
        return false;
    }

    private bool Options(int a, LiveEquivalence other, int b, Span<int> choices)
    {
        if (profiles[a] != other.profiles[b])
            return false;
        for (int i = 1; i < 16; i++)
        {
            uint color = colors[16 * a + i];
            int mask = 0;
            for (int j = 1; j < 16; j++)
                if (other.colors[16 * b + j] == color)
                    mask |= 1 << j;
            if (mask == 0)
                return false;
            choices[16 * b + i] = mask;
        }
        return true;
    }

    // Each frame lists the vectors in its span by binary coordinates.
    // Extending two bases in lockstep enumerates invertible maps only.
    [System.Runtime.CompilerServices.InlineArray(16)]
    private struct Points
    {
        private byte first;
    }

    private struct Frame
    {
        internal Points Vector, Coordinate;
        internal int Size, Mask;

        internal void Reset()
        {
            Size = Mask = 1;
            Vector[0] = Coordinate[0] = 0;
            for (int i = 1; i < 16; i++)
                Coordinate[i] = 16;
        }

        internal void Extend(int v)
        {
            for (int i = 0; i < Size; i++)
            {
                int x = v ^ Vector[i];
                Vector[i + Size] = (byte)x;
                Coordinate[x] = (byte)(i + Size);
                Mask |= 1 << x;
            }
            Size *= 2;
        }
    }

    private static bool Match(ReadOnlySpan<ulong> x, ReadOnlySpan<ulong> y, ReadOnlySpan<int> choices)
    {
        Span<Frame> src = stackalloc Frame[3], dst = stackalloc Frame[3];
        int depth = 0;
        for (int a = 0; a < 3; a++)
        {
            src[a].Reset();
            dst[a].Reset();
            // Unique colors often determine a whole basis without branching.
            for (int v = 1; v < 16 && src[a].Size < 16; v++)
            {
                int mask = choices[16 * a + v];
                if (!BitOperations.IsPow2(mask) || src[a].Coordinate[v] != 16)
                    continue;
                if ((dst[a].Mask & mask) != 0)
                    return false;
                src[a].Extend(v);
                dst[a].Extend(BitOperations.TrailingZeroCount(mask));
                depth++;
            }
            for (int i = 1; i < src[a].Size; i++)
                if ((choices[16 * a + src[a].Vector[i]] & (1 << dst[a].Vector[i])) == 0)
                    return false;
        }
        // Give each trace symmetry a separate budget for ambiguous branches.
        int budget = 1024;
        return Search(x, y, choices, src, dst, depth, 0, ref budget);
    }

    private static bool Search(ReadOnlySpan<ulong> x, ReadOnlySpan<ulong> y, ReadOnlySpan<int> choices,
        Span<Frame> src, Span<Frame> dst, int depth, int preferred, ref int budget)
    {
        if (depth == 12)
            return Verify(x, y, src, dst);

        // Prefer small color classes. For a tie, follow the preceding
        // arrow so that even repeated invertible factors constrain the next basis.
        int axis = -1, point = 0, candidates = 0, best = int.MaxValue;
        for (int a = 0; a < 3; a++)
        {
            for (int free = 65535 ^ src[a].Mask; free != 0; free &= free - 1)
            {
                int v = BitOperations.TrailingZeroCount(free);
                int options = choices[16 * a + v];
                int mask = options & ~dst[a].Mask;
                if (mask == 0)
                    return false;
                int score = BitOperations.PopCount((uint)options) * 32 + (preferred == 16 * a + v ? 0 : src[a].Size);
                if (score >= best)
                    continue;
                (axis, point, candidates, best) = (a, v, mask, score);
            }
        }
        int prev = (axis + 2) % 3;
        int follow = 16 * prev + Matrices[Leg(x[0], prev)].Apply(point);
        Frame before = src[axis], target = dst[axis];
        src[axis].Extend(point);
        bool ambiguous = !BitOperations.IsPow2(candidates);
        ulong expected = ambiguous ? Partial(x, src) : 0;
        for (; candidates != 0 && budget > 0; candidates &= candidates - 1)
        {
            int image = BitOperations.TrailingZeroCount(candidates);
            dst[axis] = target;
            dst[axis].Extend(image);
            bool compatible = true;
            for (int i = before.Size + 1; i < src[axis].Size; i++)
            {
                int options = choices[16 * axis + src[axis].Vector[i]];
                if ((options & (1 << dst[axis].Vector[i])) == 0)
                {
                    compatible = false;
                    break;
                }
            }
            if (!compatible)
                continue;
            if (ambiguous)
            {
                budget--;
                if (expected != Partial(y, dst))
                    continue;
            }
            if (Search(x, y, choices, src, dst, depth + 1, follow, ref budget))
                return true;
        }
        src[axis] = before;
        dst[axis] = target;
        return false;
    }

    // In corresponding subspaces, image membership and the coordinates
    // of every mapped output agree. Coordinate 16 means outside the span.
    // Sum per-term hashes to forget order while retaining multiplicity.
    private static ulong Partial(ReadOnlySpan<ulong> terms, Span<Frame> frames)
    {
        ulong total = 0;
        for (int j = 0; j < terms.Length;)
        {
            ulong t = terms[j];
            int start = j++;
            while (j < terms.Length && terms[j] == t)
                j++;
            ulong code = 1;
            for (int a = 0; a < 3; a++)
            {
                ref Frame input = ref frames[(a + 1) % 3];
                ref Frame output = ref frames[a];
                ref readonly Matrix matrix = ref Matrices[Leg(t, a)];
                code = unchecked(code * 7 + (uint)matrix.Rank);
                for (int i = 1; i < output.Size; i++)
                    code = unchecked(code * 3 + (uint)(matrix.Image >> output.Vector[i] & 1));
                for (int i = 1; i < input.Size; i++)
                    code = unchecked(code * 37 + output.Coordinate[matrix.Apply(input.Vector[i])]);
            }
            total = unchecked(total + (uint)(j - start) * Mix(code));
        }
        return total;
    }

    private static int Multiply(int m, int n)
    {
        ref readonly Matrix left = ref Matrices[m];
        return left.Apply(n & 15) | left.Apply(n >> 4 & 15) << 4 |
            left.Apply(n >> 8 & 15) << 8 | left.Apply(n >> 12) << 12;
    }

    // P*A=A'*Q, Q*B=B'*R and R*C=C'*P must hold with one common term permutation.
    private static bool Verify(ReadOnlySpan<ulong> x, ReadOnlySpan<ulong> y, Span<Frame> src, Span<Frame> dst)
    {
        Span<int> maps = stackalloc int[3];
        for (int a = 0; a < 3; a++)
        {
            int m = 0;
            for (int i = 0; i < 4; i++)
                m |= dst[a].Vector[src[a].Coordinate[1 << i]] << (4 * i);
            maps[a] = m;
        }
        Span<ulong> left = stackalloc ulong[x.Length], right = stackalloc ulong[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            left[i] = Triple(Multiply(maps[0], Leg(x[i], 0)), Multiply(maps[1], Leg(x[i], 1)),
                Multiply(maps[2], Leg(x[i], 2)));
            right[i] = Triple(Multiply(Leg(y[i], 0), maps[1]), Multiply(Leg(y[i], 1), maps[2]),
                Multiply(Leg(y[i], 2), maps[0]));
        }
        left.Sort();
        right.Sort();
        return left.SequenceEqual(right);
    }
}
