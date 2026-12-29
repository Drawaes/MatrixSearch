// The first 32 rank-one products are determined by two parameters
// and the matching of the reference's eight four-term contractions.
internal static class SkewFrames
{
    internal static (int[] Terms, int D) Build(int[] reference, int a, int b, int m = 1)
    {
        if (reference.Length != 2304 || m < 1 || a == 0 || b == 0 || b - a + m == 0)
            throw new ArgumentException("Singular frame");
        int[] orderP = [7, 2, 6, 3, 4, 1, 5, 0], orderQ = [2, 7, 0, 5, 1, 4, 3, 6];
        int[][] rows = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],
            [0,-b,a,-m],[b,0,-m,m],[-a,m,0,-m],[m,-m,m,0]];
        int[][] cols = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],
            [0,-m,-m,-m],[m,0,-m,-a],[m,m,0,-b],[m,a,b,0]];
        int[] four = [0, 1, 2, 3];
        static int Gcd(int u, int v) => v == 0 ? Math.Abs(u) : Gcd(v, u % v);
        static int Lcm(int u, int v) => checked(u / Gcd(u, v) * Math.Abs(v));
        static int[] Primitive(int[] v)
        {
            int g = v.Aggregate(Gcd);
            if (g == 0)
                throw new InvalidDataException("zero vector");
            return v.Select(i => i / g).ToArray();
        }
        int H(int u, int v) => u / 2 != v / 2 ? 0 : (u & v & 1) == 1 ? -1 : 1;
        int d = 4;
        var factors = new List<(int[] A, int[] B, int[] C, int Dot)>();
        for (int k = 0; k < 32; k++)
        {
            int off = k * 48;
            var mid = Enumerable.Range(0, 16).Select(i => four.Sum(j => reference[off + 4 * (i / 4) + j] * H(j, i % 4))).ToArray();
            int ii = Array.FindIndex(reference, off + 32, 16, v => v != 0) - off - 32;
            int jj = Array.FindIndex(reference, off + 16, 16, v => v != 0) - off - 16;
            var x = Primitive(four.Select(i => reference[off + 32 + 4 * (ii / 4) + i]).ToArray());
            var y = Primitive(four.Select(i => four.Sum(j => H(i, j) * reference[off + 16 + 4 * j + jj % 4])).ToArray());
            int l = 0, r = 0;
            for (int i = 1; i < 4; i++)
            {
                if (mid[4 * i] * mid[0] > 0)
                    l |= 8 >> i;
                if (mid[i] * mid[0] > 0)
                    r |= 8 >> i;
            }
            int test = Enumerable.Range(0, 16).Sum(t => mid[t] * x[t / 4] * y[t % 4]);
            if (test == 0 || mid.Any(v => Math.Abs(v * 4) != Math.Abs(test)))
                throw new InvalidDataException("reference contraction");
            var p = Primitive(rows[Array.IndexOf(orderP, l)]);
            var q = Primitive(cols[Array.IndexOf(orderQ, r)]);
            int dot = four.Sum(i => p[i] * q[i]);
            if (dot == 0)
                throw new InvalidDataException("zero pairing");
            d = Lcm(d, dot);
            factors.Add((q.SelectMany(i => x.Select(j => i * j)).ToArray(),
                mid.Select(v => v * 4 / test).ToArray(), y.SelectMany(i => p.Select(j => i * j)).ToArray(), dot));
        }
        if (d > 120)
            throw new ArgumentOutOfRangeException(nameof(m));
        var result = new int[32 * 48];
        for (int k = 0; k < 32; k++)
        {
            var (u, v, w, dot) = factors[k];
            for (int i = 0; i < 16; i++)
            {
                result[48 * k + i] = u[i] * d;
                result[48 * k + 16 + i] = v[i] * (d / 4);
                result[48 * k + 32 + i] = w[i] * (d / dot);
            }
        }
        return (result, d);
    }
}
