internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Each nonzero pair coefficient c determines exactly one replacement value
        // that clears the cell: old + residual / c. All other replacements lose
        // the cells that are already correct. Tally all p choices in one scan.
        internal static void ScoreCoordinateValues(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> residual,
            int index, ReadOnlySpan<int> inverse, Span<int> deltas)
        {
            deltas.Clear();
            int axis = index % Width / 16, coordinate = index % 16;
            int start = index / Width * Width;
            int left = start + 16 * ((axis + 1) % 3), right = start + 16 * ((axis + 2) % 3);
            int current = Mod(x[index], p);
            int lost = 0;
            for (int j = 0; j < 16; j++)
            {
                int b = Mod(x[left + j], p);
                if (b == 0)
                    continue;
                for (int k = 0; k < 16; k++)
                {
                    int c = Mod(x[right + k], p);
                    if (c == 0)
                        continue;
                    int error = residual[Index47(axis, coordinate, (j << 4) | k)];
                    if (error == 0)
                        lost++;
                    else
                        deltas[(current + error * inverse[b * c % p]) % p]--;
                }
            }
            for (int value = 0; value < p; value++)
                deltas[value] += lost;
            deltas[current] = 0;
        }

        // Exact O(16^2) incremental tensor-error change when x[coordIdx] is replaced by newVal (mod p).
        internal static int SingleCoordErrorDelta(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> res, int coordIdx, int newVal)
        {
            int oldVal = Mod(x[coordIdx], p);
            int diff = Mod(newVal - oldVal, p);
            if (diff == 0)
                return 0;
            int a = coordIdx % Width / 16, i = coordIdx % 16, baseT = coordIdx / Width * Width;
            int offB = baseT + 16 * ((a + 1) % 3), offC = baseT + 16 * ((a + 2) % 3);
            int effect = 0;
            for (int j = 0; j < 16; j++)
            {
                int bv = Mod(x[offB + j], p);
                if (bv == 0)
                    continue;
                int u = bv * diff % p;
                for (int k = 0; k < 16; k++)
                {
                    int cv = Mod(x[offC + k], p);
                    if (cv == 0)
                        continue;
                    int e = Mod(res[Index47(a, i, (j << 4) | k)], p);
                    effect += e == 0 ? 1 : (e - u * cv) % p == 0 ? -1 : 0;
                }
            }
            return effect;
        }

        internal static void ApplySingleCoordResidualDelta(ReadOnlySpan<int> x, int p, Span<int> res, int coordIdx, int oldVal, int newVal)
        {
            int diff = Mod(newVal - oldVal, p);
            if (diff == 0)
                return;
            int a = coordIdx % Width / 16, i = coordIdx % 16, baseT = coordIdx / Width * Width;
            int offB = baseT + 16 * ((a + 1) % 3), offC = baseT + 16 * ((a + 2) % 3);
            for (int j = 0; j < 16; j++)
            {
                int bv = Mod(x[offB + j], p);
                if (bv == 0)
                    continue;
                int u = bv * diff % p;
                for (int k = 0; k < 16; k++)
                {
                    int cv = Mod(x[offC + k], p);
                    if (cv == 0)
                        continue;
                    int idx = Index47(a, i, (j << 4) | k);
                    res[idx] = Mod(res[idx] - u * cv, p);
                }
            }
        }
    }
}
