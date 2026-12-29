using System.Numerics;

// Counts changed projective pairs against the transported parent or exact reference.
// A repeated factor can belong to several parent terms. Match by intersecting
// term masks, and ignore signs on each factor independently.
internal sealed class SupportDisplacement
{
    private readonly Dictionary<uint, ulong>[] slots = [new(48), new(48), new(48)];
    private readonly uint[] entry = new uint[141];
    private readonly ulong[] label = new ulong[141];
    private readonly int[] outside = new int[3];
    private readonly int goal;
    private static uint Encode(int[] x, int offset)
    {
        uint a = 0;
        for (int j = 0; j < 16; j++)
            a |= (uint)x[offset + j] << (2 * j);
        return a;
    }
    private static uint Line(uint v) => Math.Min(v, ((v & 0x55555555u) << 1) | ((v & 0xaaaaaaaau) >> 1));
    internal int[] Parent { get; }
    internal int Duration { get; }
    internal SupportDisplacement(int[] parent, int goal, int duration = 54)
    {
        if (duration is not (9 or 18 or 27 or 54))
            throw new ArgumentOutOfRangeException(nameof(duration));
        Duration = duration;
        if (parent.Length != 2256 && parent.Length != 2304)
            throw new ArgumentException("Expected 47 or 48 products");
        this.goal = goal;
        Parent = parent.ToArray();
        Reload();
    }
    internal void Reload()
    {
        for (int a = 0; a < 3; a++)
        {
            slots[a].Clear();
            for (int t = 0; t < Parent.Length / 48; t++)
            {
                uint key = Line(Encode(Parent, t * 48 + a * 16));
                if (key != 0)
                    slots[a][key] = slots[a].GetValueOrDefault(key) | (1UL << t);
            }
        }
    }
    // BC needs nine new products against the supplied 48-term frame.
    // All three goals against a 47-term parent are heuristic.
    private int Goal(int pair) => Parent.Length == 2304 && pair == 1 ? 9 : goal;
    internal int Deficit(int[] v)
    {
        for (int t = 0; t < 141; t++)
        {
            uint key = entry[t] = Encode(v, t * 16);
            label[t] = slots[t % 3].GetValueOrDefault(Line(key));
        }
        int total = 0;
        for (int a = 0; a < 3; a++)
        {
            int n = 0;
            for (int t = 0; t < 141; t += 3)
                if ((label[t + a] & label[t + (a + 1) % 3]) == 0)
                    n++;
            outside[a] = n;
            total += Math.Max(0, Goal(a) - n);
        }
        return total;
    }
    internal int Delta(int term, int axis, int coordinate, int value)
    {
        int slot = term * 3 + axis;
        uint x = entry[slot];
        uint y = (x & ~(3u << (coordinate * 2))) | ((uint)value << (coordinate * 2));
        ulong old = label[slot], next = slots[axis].GetValueOrDefault(Line(y));
        if (old == next)
            return 0;
        int diff = 0;
        for (int direction = 0; direction < 2; direction++)
        {
            int pair = direction == 0 ? axis : (axis + 2) % 3;
            ulong other = label[term * 3 + (direction == 0 ? (axis + 1) % 3 : pair)];
            bool was = (old & other) != 0, now = (next & other) != 0;
            if (was == now)
                continue;
            if (was && outside[pair] < Goal(pair))
                diff--;
            if (now && outside[pair] <= Goal(pair))
                diff++;
        }
        return diff;
    }

    // The ranks are measured modulo the transported 48-term reference.
    // Use only for telemetry. Every outcome still goes to exact completion.
    internal bool Passed(int[] terms)
    {
        if (Parent.Length != 2304)
            throw new InvalidOperationException("Need a rank-48 reference");
        if (Deficit(terms) != 0)
            return false;
        for (int axis = 0; axis < 3; axis++)
            if (Cut(Parent, terms, axis, 3) < 3)
                return false;
        return true;
    }

    private static uint Neg(uint x) => (x >> 16) | (x << 16);
    private static uint Pack(int[] t, int off)
    {
        uint x = 0;
        for (int i = 0; i < 16; i++)
        {
            int v = t[off + i];
            if (v != 0)
                x |= 1U << (i + 16 * (v - 1));
        }
        return x;
    }
    private static uint Sum(uint x, uint y)
    {
        uint a = x & 65535, b = x >> 16, c = y & 65535, d = y >> 16;
        uint u = ~(a | b), v = ~(c | d);
        return (a & v) | (u & c) | (b & d) | (((b & v) | (u & d) | (a & c)) << 16);
    }
    private static int Cut(int[] reference, int[] x, int axis, int cap)
    {
        Span<uint> basis = stackalloc uint[256 * 16];
        Span<int> used = stackalloc int[256];
        used.Clear();
        Span<uint> row = stackalloc uint[16];
        int rank = 0;
        for (int t = 0; t < 2; t++)
        {
            var terms = t == 0 ? reference : x;
            for (int i = 0; i < terms.Length; i += 48)
            {
                uint y = Pack(terms, i + 16 * ((axis + 1) % 3));
                for (int j = 0; j < 16; j++)
                    row[j] = terms[i + axis * 16 + j] switch { 0 => 0, 1 => y, _ => Neg(y) };
                for (int j = 0; j < 16; j++)
                    while (row[j] != 0)
                    {
                        int pos = BitOperations.TrailingZeroCount((row[j] | (row[j] >> 16)) & 65535);
                        int h = j * 16 + pos;
                        bool minus = (row[j] & (1u << pos)) == 0;
                        if (used[h] == 0)
                        {
                            used[h] = 1;
                            for (int k = j; k < 16; k++)
                                basis[h * 16 + k] = minus ? Neg(row[k]) : row[k];
                            rank++;
                            if (rank >= 48 + cap)
                                return cap;
                            goto EndRow;
                        }
                        for (int k = j; k < 16; k++)
                        {
                            uint v = basis[h * 16 + k];
                            row[k] = Sum(row[k], minus ? v : Neg(v));
                        }
                    }
            EndRow:
                ;
            }
            if (t == 0 && rank != 48)
                throw new InvalidDataException("Dependent reference");
        }
        return rank - 48;
    }

}
