using System.Numerics;
using System.Security.Cryptography;

internal static partial class SpanChecks
{
    // Build the actual 256-coordinate spaces and contract a row-reduced
    // basis. Its vectors generally aren't simple products. Pivot from the
    // opposite end to the packed implementation.
    private static BigInteger[] Basis(IEnumerable<BigInteger> vectors)
    {
        var pivots = new BigInteger[256];
        foreach (var vector in vectors)
        {
            var x = vector;
            while (!x.IsZero)
            {
                int lead = (int)x.GetBitLength() - 1;
                if (pivots[lead].IsZero)
                {
                    pivots[lead] = x;
                    break;
                }
                x ^= pivots[lead];
            }
        }
        return pivots.Where(x => !x.IsZero).ToArray();
    }

    private static BigInteger Outer(int x, int y)
    {
        BigInteger result = 0;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                if (((x >> i) & (y >> j) & 1) != 0)
                    result |= BigInteger.One << (16 * i + j);
        return result;
    }

    private static string SideReference(BigInteger[] basis, bool reverse)
    {
        int[,] rows = new int[basis.Length, 16];
        for (int t = 0; t < basis.Length; t++)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int bit = reverse ? 16 * j + i : 16 * i + j;
                    if (!((basis[t] >> bit) & 1).IsZero)
                        rows[t, i] |= 1 << j;
                }

        var axes = new string[2];
        for (int axis = 0; axis < 2; axis++)
        {
            var dimensions = new byte[15];
            for (int v = 1; v < 16; v++)
            {
                var images = new BigInteger[basis.Length];
                for (int t = 0; t < basis.Length; t++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            if ((v & (1 << i)) != 0)
                                images[t] ^= (BigInteger)rows[t, axis == 0 ? 4 * i + j : 4 * j + i] << (16 * j);
                dimensions[v - 1] = (byte)Basis(images).Length;
            }
            var lines = new List<string>();
            for (int i = 1; i <= 15; i++)
                for (int j = i + 1; j <= 15; j++)
                    for (int k = j + 1; k <= 15; k++)
                    {
                        if ((i ^ j ^ k) != 0)
                            continue;
                        byte[] values = [dimensions[i - 1], dimensions[j - 1], dimensions[k - 1]];
                        lines.Add(Convert.ToHexString(values.Order().ToArray()));
                    }
            Require(lines.Count == 35, "Binary projective lines");
            axes[axis] = string.Concat(lines.Order(StringComparer.Ordinal));
        }
        return string.Concat(axes.Order(StringComparer.Ordinal));
    }

    private static (string Key, string Dimensions) Reference(ulong[] terms)
    {
        var pairs = new List<string>();
        for (int a = 0; a < 3; a++)
        {
            int b = (a + 1) % 3;
            var basis = Basis(terms.Select(t => Outer(Leg(t, a), Leg(t, b))));
            // Force a change of generators even for a coordinate subspace.
            for (int t = 1; t < basis.Length; t++)
                basis[t] ^= basis[t - 1];
            string[] sides = [SideReference(basis, false), SideReference(basis, true)];
            pairs.Add(basis.Length.ToString("X2") + string.Concat(sides.Order(StringComparer.Ordinal)));
        }
        byte[] bytes = Convert.FromHexString(string.Concat(pairs.Order(StringComparer.Ordinal)));
        string key = "PS1-" + Convert.ToHexString(SHA256.HashData(bytes));
        return (key, string.Join("/", pairs.Select(p => Convert.ToInt32(p[..2], 16)).Order()));
    }

    private static void Exact(ulong[] terms)
    {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                int error = i % 4 == j / 4 ? 1 << (4 * (j % 4) + i / 4) : 0;
                foreach (ulong t in terms)
                    if (((Leg(t, 0) >> i) & (Leg(t, 1) >> j) & 1) != 0)
                        error ^= Leg(t, 2);
                Require(error == 0, "Invalid binary identity");
            }
    }
}
