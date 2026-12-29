using System.Numerics;

// For each leg, find how many independent target slices are missing
// from the span of the opposite factor pairs. Each ternary elimination
// row uses 47 product columns and 16 target columns in two bit planes.
internal static class SliceRecode
{
    private readonly record struct Row(ulong P, ulong N)
    {
        public ulong Live => P | N;
        public Row Minus() => new(N, P);
        public Row Plus(Row y)
        {
            ulong a = ~Live, b = ~y.Live;
            return new((P & b) | (a & y.P) | (N & y.N), (N & b) | (a & y.N) | (P & y.P));
        }
    }

    private static Row Reduce(Span<Row> basis, Row row)
    {
        while (row.Live != 0)
        {
            int k = BitOperations.TrailingZeroCount(row.Live);
            if (basis[k].Live == 0)
                break;
            row = row.Plus((row.N >> k & 1) != 0 ? basis[k] : basis[k].Minus());
        }
        return row;
    }

    private static int Missing(int[] x, int axis)
    {
        if (x.Length != 2256 || (uint)axis > 2)
            throw new ArgumentException("Expected 47 ternary products");
        Span<Row> first = stackalloc Row[16], second = stackalloc Row[16], basis = stackalloc Row[63];
        basis.Clear();
        int a = 16 * ((axis + 1) % 3), b = 16 * ((axis + 2) % 3);
        for (int i = 0; i < 16; i++)
        {
            ulong p = 0, n = 0, q = 0, r = 0;
            for (int t = 0; t < 47; t++)
            {
                int l = x[t * 48 + a + i], h = x[t * 48 + b + i];
                if (l == 1)
                    p |= 1UL << t;
                if (l == 2)
                    n |= 1UL << t;
                if (h == 1)
                    q |= 1UL << t;
                if (h == 2)
                    r |= 1UL << t;
            }
            first[i] = new(p, n);
            second[i] = new(q, r);
        }
        int defect = 0;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                var u = first[i];
                var v = second[j];
                ulong target = i % 4 == j / 4 ? 1UL << (47 + 4 * (j % 4) + i / 4) : 0;
                var row = Reduce(basis, new((u.P & v.P) | (u.N & v.N) | target, (u.P & v.N) | (u.N & v.P)));
                if (row.Live == 0)
                    continue;
                int k = BitOperations.TrailingZeroCount(row.Live);
                basis[k] = (row.N >> k & 1) != 0 ? row.Minus() : row;
                if (k >= 47)
                    defect++;
            }
        return defect;
    }

    internal static int Sum(int[] x) => Missing(x, 0) + Missing(x, 1) + Missing(x, 2);
}
