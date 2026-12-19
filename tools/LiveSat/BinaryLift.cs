using System.Numerics;

internal static class BinaryLift
{
    // Solve J(x) h = (target - sum(x))/2 over F2 for all coefficients,
    // including zeros and products outside the current CP-SAT window.
    internal static int[]? Solve(int[] x, int[] target, out int conflict)
    {
        int words = (x.Length + 63) / 64;
        ulong[]?[] basis = new ulong[x.Length][];
        int[] rhs = new int[x.Length];
        ulong[] row = new ulong[words];
        for (int u = 0; u < target.Length; u++)
        {
            int d = target[u];
            Array.Clear(row);
            for (int t = 0; t < x.Length; t += 48)
            {
                int a = t + (u >> 8), b = t + 16 + (u >> 4 & 15), c = t + 32 + (u & 15);
                d -= x[a] * x[b] * x[c];
                if ((x[b] & x[c]) != 0) row[a >> 6] |= 1UL << (a & 63);
                if ((x[a] & x[c]) != 0) row[b >> 6] |= 1UL << (b & 63);
                if ((x[a] & x[b]) != 0) row[c >> 6] |= 1UL << (c & 63);
            }
            if ((d & 1) != 0) throw new InvalidDataException("Inexact binary candidate");
            d = (d >> 1) & 1;
            int w = 0;
            while (w < words)
            {
                if (row[w] == 0) { w++; continue; }
                int lead = 64 * w + BitOperations.TrailingZeroCount(row[w]);
                if (basis[lead] is not { } pivot)
                {
                    basis[lead] = row;
                    rhs[lead] = d;
                    row = new ulong[words];
                    d = 0;
                    break;
                }
                for (int j = w; j < words; j++) row[j] ^= pivot[j];
                d ^= rhs[lead];
            }
            if (d != 0)
            {
                conflict = u;
                return null;
            }
        }

        conflict = -1;
        int[] result = (int[])x.Clone();
        ulong[] high = new ulong[words];
        for (int i = x.Length - 1; i >= 0; i--)
        {
            if (basis[i] is not { } pivot) continue;
            int parity = rhs[i];
            for (int w = i >> 6; w < words; w++) parity ^= BitOperations.PopCount(high[w] & pivot[w]);
            if ((parity & 1) == 0) continue;
            high[i >> 6] |= 1UL << (i & 63);
            result[i] += 2;
        }
        return result;
    }
}
