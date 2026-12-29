using System.Numerics;

// For an exact binary parent, write each low bit as x_i XOR delta_i.
// Propagate singleton products and eliminate homogeneous linear equations
// in the deltas. Leave genuinely nonlinear rows to CP-SAT.
internal static class BinaryReduction
{
    internal static bool CanChange(int[] x, int[] terms, bool[] mask, out bool[] fixedLow)
    {
        if (terms.Length > 32)
            throw new ArgumentOutOfRangeException(nameof(terms));
        int n = terms.Length * 48, words = (n + 63) / 64;
        fixedLow = new bool[x.Length];
        int[] index = new int[n];
        // Each row stores which selected products can contribute at that cell.
        Span<uint> rows = stackalloc uint[4096];
        rows.Clear();
        for (int i = 0; i < terms.Length; i++)
        {
            int t = terms[i];
            for (int j = 0; j < 48; j++)
                index[48 * i + j] = t + j;
            for (int a = 0; a < 16; a++)
                if (mask[t + a])
                    for (int b = 0; b < 16; b++)
                        if (mask[t + 16 + b])
                            for (int c = 0; c < 16; c++)
                                if (mask[t + 32 + c])
                                    rows[256 * a + 16 * b + c] |= 1u << i;
        }

        ulong[] basis = new ulong[n * words];
        Span<ulong> row = stackalloc ulong[words];
        bool progress;
        do
        {
            progress = false;
            Array.Clear(basis);
            for (int u = 0; u < rows.Length; u++)
            {
                if (rows[u] == 0)
                    continue;
                int count = 0, last = 0;
                bool linear = true;
                row.Clear();
                for (uint slots = rows[u]; slots != 0; slots &= slots - 1)
                {
                    int i = BitOperations.TrailingZeroCount(slots), t = terms[i];
                    int a = t + (u >> 8), b = t + 16 + (u >> 4 & 15), c = t + 32 + (u & 15);
                    if (fixedLow[a] && x[a] == 0 || fixedLow[b] && x[b] == 0 || fixedLow[c] && x[c] == 0)
                        continue;
                    int free = (fixedLow[a] ? 0 : 1) + (fixedLow[b] ? 0 : 1) + (fixedLow[c] ? 0 : 1);
                    if (free == 0)
                        continue;
                    count++;
                    last = t;
                    if (free != 1)
                    {
                        linear = false;
                        continue;
                    }
                    int j = 48 * i + (!fixedLow[a] ? a : !fixedLow[b] ? b : c) - t;
                    row[j >> 6] |= 1UL << (j & 63);
                }
                if (count == 0)
                    continue;
                if (count == 1)
                {
                    // All other contributions are fixed, so this product has
                    // its original value. A one fixes every remaining factor.
                    int a = last + (u >> 8), b = last + 16 + (u >> 4 & 15), c = last + 32 + (u & 15);
                    if (linear || (x[a] & x[b] & x[c]) != 0)
                    {
                        fixedLow[a] = fixedLow[b] = fixedLow[c] = true;
                        progress = true;
                    }
                    continue;
                }
                if (linear)
                    Insert(row, basis);
            }
            // Back substitution also detects a forced bit when several rows
            // have cancelling dependencies on the same free variables.
            for (int i = n - 1; i >= 0; i--)
            {
                var pivot = basis.AsSpan(i * words, words);
                if (pivot[i >> 6] == 0)
                    continue;
                pivot[i >> 6] ^= 1UL << (i & 63);
                bool forced = true;
                for (int w = i >> 6; w < words && forced; w++)
                    while (pivot[w] != 0)
                    {
                        int col = 64 * w + BitOperations.TrailingZeroCount(pivot[w]);
                        if (fixedLow[index[col]])
                            pivot[w] &= pivot[w] - 1;
                        else if (basis[col * words + w] == 0)
                        {
                            forced = false;
                            break;
                        }
                        else
                            for (int j = w; j < words; j++)
                                pivot[j] ^= basis[col * words + j];
                    }
                pivot[i >> 6] |= 1UL << (i & 63);
                if (forced && !fixedLow[index[i]])
                {
                    fixedLow[index[i]] = true;
                    progress = true;
                }
            }
        } while (progress);

        int movable = 0;
        foreach (int t in terms)
            for (int j = t; j < t + 48; j++)
                if (mask[j] && !fixedLow[j])
                {
                    movable++;
                    break;
                }
        return movable >= 2;
    }

    private static void Insert(Span<ulong> row, ulong[] basis)
    {
        for (int w = 0; w < row.Length; w++)
            while (row[w] != 0)
            {
                int lead = 64 * w + BitOperations.TrailingZeroCount(row[w]);
                var pivot = basis.AsSpan(lead * row.Length, row.Length);
                if (pivot[w] == 0)
                {
                    row.CopyTo(pivot);
                    return;
                }
                for (int j = w; j < row.Length; j++)
                    row[j] ^= pivot[j];
            }
    }
}
