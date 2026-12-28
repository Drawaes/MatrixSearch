internal static unsafe partial class RankGpu
{
    sealed partial class LiveState
    {
        // Exact O(16^2) incremental tensor-error change when x[coordIdx] is replaced by newVal (mod p).
        internal static int SingleCoordErrorDelta(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> res, int coordIdx, int newVal)
        {
            int oldVal = Mod(x[coordIdx], p);
            int diff = Mod(newVal - oldVal, p);
            if (diff == 0) return 0;
            int a = coordIdx % Width / 16, i = coordIdx % 16, baseT = coordIdx / Width * Width;
            int offB = baseT + 16 * ((a + 1) % 3), offC = baseT + 16 * ((a + 2) % 3);
            int effect = 0;
            for (int j = 0; j < 16; j++)
            {
                int bv = Mod(x[offB + j], p);
                if (bv == 0) continue;
                int u = bv * diff % p;
                for (int k = 0; k < 16; k++)
                {
                    int cv = Mod(x[offC + k], p);
                    if (cv == 0) continue;
                    int e = Mod(res[Index47(a, i, (j << 4) | k)], p);
                    effect += e == 0 ? 1 : (e - u * cv) % p == 0 ? -1 : 0;
                }
            }
            return effect;
        }

        internal static void ApplySingleCoordResidualDelta(ReadOnlySpan<int> x, int p, Span<int> res, int coordIdx, int oldVal, int newVal)
        {
            int diff = Mod(newVal - oldVal, p);
            if (diff == 0) return;
            int a = coordIdx % Width / 16, i = coordIdx % 16, baseT = coordIdx / Width * Width;
            int offB = baseT + 16 * ((a + 1) % 3), offC = baseT + 16 * ((a + 2) % 3);
            for (int j = 0; j < 16; j++)
            {
                int bv = Mod(x[offB + j], p);
                if (bv == 0) continue;
                int u = bv * diff % p;
                for (int k = 0; k < 16; k++)
                {
                    int cv = Mod(x[offC + k], p);
                    if (cv == 0) continue;
                    int idx = Index47(a, i, (j << 4) | k);
                    res[idx] = Mod(res[idx] - u * cv, p);
                }
            }
        }
    }
}
