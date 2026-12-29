using System.Numerics;

internal static class BinaryLift
{
    internal sealed record Analysis(int[]? Lift, int[] Certificate, int Failures);

    internal static int[]? Solve(int[] x, int[] target, out int conflict)
    {
        var analysis = Analyze(x, target);
        conflict = analysis.Certificate.LastOrDefault(-1);
        return analysis.Lift;
    }

    // Solve J(x) h = (target - sum(x))/2 over F2 for all coefficients,
    // including zeros and products outside the current CP-SAT window.
    internal static Analysis Analyze(int[] x, int[] target)
    {
        int words = (x.Length + 63) / 64;
        ulong[]?[] basis = new ulong[x.Length][];
        int[] rhs = new int[x.Length];
        ulong[] row = new ulong[words];
        // Each pivot records the earlier pivot rows used to obtain it.
        // Expand the dependencies only for inconsistent equations.
        int[] source = new int[x.Length];
        ulong[][] dependencies = new ulong[target.Length][];
        ulong[] used = new ulong[(target.Length + 63) / 64];
        int failures = 0;
        int[] certificate = [];
        for (int u = 0; u < target.Length; u++)
        {
            int d = target[u];
            Array.Clear(row);
            for (int t = 0; t < x.Length; t += 48)
            {
                int a = t + (u >> 8), b = t + 16 + (u >> 4 & 15), c = t + 32 + (u & 15);
                d -= x[a] * x[b] * x[c];
                if ((x[b] & x[c]) != 0)
                    row[a >> 6] |= 1UL << (a & 63);
                if ((x[a] & x[c]) != 0)
                    row[b >> 6] |= 1UL << (b & 63);
                if ((x[a] & x[b]) != 0)
                    row[c >> 6] |= 1UL << (c & 63);
            }
            if ((d & 1) != 0)
                throw new InvalidDataException("Inexact binary candidate");
            d = (d >> 1) & 1;
            Array.Clear(used);
            int w = 0;
            while (w < words)
            {
                if (row[w] == 0)
                {
                    w++;
                    continue;
                }
                int lead = 64 * w + BitOperations.TrailingZeroCount(row[w]);
                if (basis[lead] is not { } pivot)
                {
                    basis[lead] = row;
                    rhs[lead] = d;
                    source[lead] = u;
                    dependencies[u] = used[..((u >> 6) + 1)];
                    row = new ulong[words];
                    d = 0;
                    break;
                }
                for (int j = w; j < words; j++)
                    row[j] ^= pivot[j];
                int origin = source[lead];
                used[origin >> 6] ^= 1UL << (origin & 63);
                d ^= rhs[lead];
            }
            if (d == 0)
                continue;
            failures++;
            if (failures <= 8)
            {
                // The resulting set S satisfies XOR J[S] = 0 and XOR rhs[S] = 1.
                List<int> cells = [u];
                for (int i = u - 1; i >= 0; i--)
                {
                    if ((used[i >> 6] & (1UL << (i & 63))) == 0)
                        continue;
                    cells.Add(i);
                    var previous = dependencies[i];
                    for (int j = 0; j < previous.Length; j++)
                        used[j] ^= previous[j];
                }
                if (certificate.Length == 0 || cells.Count < certificate.Length)
                {
                    cells.Reverse();
                    certificate = cells.ToArray();
                }
            }
        }

        if (failures != 0)
            return new(null, certificate, failures);
        int[] result = (int[])x.Clone();
        ulong[] high = new ulong[words];
        for (int i = x.Length - 1; i >= 0; i--)
        {
            if (basis[i] is not { } pivot)
                continue;
            int parity = rhs[i];
            for (int w = i >> 6; w < words; w++)
                parity ^= BitOperations.PopCount(high[w] & pivot[w]);
            if ((parity & 1) == 0)
                continue;
            high[i >> 6] |= 1UL << (i & 63);
            result[i] += 2;
        }
        return new(result, [], 0);
    }
}
