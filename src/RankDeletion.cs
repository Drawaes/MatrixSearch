internal static partial class RankGpu
{
    // For tr(UVW), apply an elementary basis change to adjacent legs.
    // Move powers of two between factors without rounding their product.
    private static int[]? RepairControl(double[]? source, int variant, out int d)
    {
        d = variant == 0 ? 4 : 8;
        if (source?.Length != 48 * Width || CanonicalGridInput(source) is not { } x)
            return null;
        if (variant != 0)
        {
            int code = (variant - 1) % 72, leg = code / 24, a = code / 6 % 4, b = (a + 1 + code / 2 % 3) % 4;
            int sign = code % 2 == 0 ? 1 : -1;
            for (int t = 0; t < x.Length; t += Width)
            {
                int left = t + 16 * leg, right = t + 16 * ((leg + 1) % 3);
                for (int i = 0; i < 4; i++)
                {
                    x[left + 4 * i + b] += sign * x[left + 4 * i + a];
                    x[right + 4 * a + i] -= sign * x[right + 4 * b + i];
                }
                for (int l = 0; l < 2; l++)
                {
                    int start = t + 16 * l;
                    bool large = false;
                    for (int i = 0; i < 16; i++)
                        large |= Math.Abs(x[start + i]) > 1;
                    if (!large)
                        continue;
                    for (int i = 0; i < 16; i++)
                    {
                        x[start + i] /= 2;
                        x[t + 32 + i] *= 2;
                    }
                }
            }
        }
        int[] f = new int[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            double value = x[i] * d;
            if (value != Math.Round(value) || Math.Abs(value) > GridLimit(i, d))
                return null;
            f[i] = (int)value;
        }
        return HasProducts(f) && !GridResidual(f, d).AsSpan().ContainsAnyExcept(0) ? f : null;
    }

    private static int[] DropProducts(int[] control, int d, int rank, Random random, bool vary, bool wide = false)
    {
        int total = control.Length / Width;
        var terms = new List<(int Cell, int Value)>[total];
        for (int t = 0; t < total; t++)
        {
            terms[t] = [];
            int start = t * Width;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int ab = control[start + i] * control[start + 16 + j];
                    if (ab == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        int v = ab * control[start + 32 + k];
                        if (v != 0)
                            terms[t].Add((256 * i + 16 * j + k, v));
                    }
                }
        }
        int[] residual = new int[4096];
        List<int> retained = Enumerable.Range(0, total).ToList();
        double Damage(int t)
        {
            int delta = 0;
            long squares = 0;
            foreach (var (n, v) in terms[t])
            {
                int old = residual[n], next = old + v;
                delta += (old == 0 ? 1 : next == 0 ? -1 : 0) * CellWeight(n);
                squares += (long)next * next - (long)old * old;
            }
            return delta + .25 * squares / Math.Pow(d, 6);
        }
        while (retained.Count > rank)
        {
            int drop = retained.OrderBy(Damage).ElementAt(wide && retained.Count == total ? random.Next(total) : vary ? random.Next(Math.Min(5, retained.Count)) : 0);
            foreach (var (n, v) in terms[drop])
                residual[n] += v;
            retained.Remove(drop);
        }
        int[] f = new int[rank * Width];
        for (int i = 0; i < rank; i++)
            Array.Copy(control, retained[i] * Width, f, i * Width, Width);
        return f;
    }
}
