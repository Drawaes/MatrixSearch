internal sealed class Coordinates
{
    readonly int[,] forward = new int[4, 4], inverse = new int[4, 4];
    readonly int p;

    // Evaluate at the four nontrivial fifth roots. Invert on polynomials
    // of degree <= 3 by subtracting the missing x^4 coefficient.
    internal Coordinates(int prime)
    {
        p = prime;
        int[] roots = Enumerable.Range(2, p - 2).Where(x => (long)x * x * x * x * x % p == 1).ToArray();
        if (roots.Length != 4)
            throw new Exception("Fifth roots");
        for (int i = 0; i < 4; i++)
        {
            int t = roots[i], z = 1;
            for (int j = 0; j < 4; j++)
            {
                forward[i, j] = z;
                int val = Enumerable.Range(1, p - 1).First(x => x * z % p == 1);
                inverse[j, i] = (val + p - t) * Enumerable.Range(1, p - 1).First(x => 5 * x % p == 1) % p;
                z = z * t % p;
            }
        }
        int[] units = new int[16 * 16];
        for (int j = 0; j < 16; j++)
            units[j * 17] = 1;
        if (!Convert(Convert(units, true), false).SequenceEqual(units))
            throw new Exception("Inverse");
    }

    internal int[] Convert(int[] input, bool toCatalog)
    {
        var a = toCatalog ? inverse : forward;
        var b = toCatalog ? forward : inverse;
        int[] output = new int[input.Length];
        for (int t = 0; t < input.Length; t += 16)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    int v = 0;
                    for (int r = 0; r < 4; r++)
                        for (int c = 0; c < 4; c++)
                            v += a[i, r] * input[t + r * 4 + c] * b[c, j];
                    output[t + 4 * i + j] = v % p;
                }
        return output;
    }
}
