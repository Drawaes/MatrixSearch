internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        public long SubspaceFits { get; set; }
        public long DeepFits { get; set; }
        public long ExtraSweeps { get; set; }
        public double? BestGroupLoss { get; set; }
    }

    // Twice reorthogonalize the mode fibers. This numerical change of
    // coordinates only affects the optimizer, never a rejection certificate.
    private static double[][] FiberBasis(int[] tensor, int axis)
    {
        List<double[]> basis = [];
        bool[] active = new bool[16];
        Span<double> v = stackalloc double[16];
        for (int col = 0; col < 256; col++)
        {
            double norm = 0;
            for (int i = 0; i < 16; i++)
            {
                v[i] = tensor[SliceIndex(axis, i, col / 16, col % 16)];
                active[i] |= v[i] != 0;
                norm += v[i] * v[i];
            }
            if (norm == 0 || basis.Count == 16)
                continue;
            for (int pass = 0; pass < 2; pass++)
                foreach (var q in basis)
                {
                    double weight = Inner(v, q);
                    for (int j = 0; j < 16; j++)
                        v[j] -= weight * q[j];
                }
            double size = Inner(v, v);
            if (size <= 1e-24 * norm)
                continue;
            double scale = 1 / Math.Sqrt(size);
            for (int j = 0; j < 16; j++)
                v[j] *= scale;
            basis.Add(v.ToArray());
        }
        if (basis.Count == active.Count(x => x))
        {
            basis.Clear();
            for (int i = 0; i < 16; i++)
                if (active[i])
                {
                    var e = new double[16];
                    e[i] = 1;
                    basis.Add(e);
                }
        }
        return basis.ToArray();
    }

    private static float[] CompressTarget(int[] tensor, int d, double[][][] q)
    {
        double[] a = Array.ConvertAll(tensor, v => (double)v / (d * d * d)), b = new double[4096];
        for (int leg = 0; leg < 3; leg++)
        {
            Array.Clear(b);
            for (int i = 0; i < q[leg].Length; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        double sum = 0;
                        for (int c = 0; c < 16; c++)
                            sum += q[leg][i][c] * a[SliceIndex(leg, c, j, k)];
                        b[SliceIndex(leg, i, j, k)] = sum;
                    }
            (a, b) = (b, a);
        }
        float[] target = new float[q[0].Length * q[1].Length * q[2].Length];
        int pos = 0;
        for (int i = 0; i < q[0].Length; i++)
            for (int j = 0; j < q[1].Length; j++)
                for (int k = 0; k < q[2].Length; k++)
                    target[pos++] = (float)a[256 * i + 16 * j + k];
        return target;
    }

    private static float[] LocalStarts(int[] f, int d, int[] slots, double[][][] q, int count, Random rng)
    {
        int stride = slots.Length * Width;
        float[] starts = new float[count * stride];
        for (int t = 0; t < slots.Length; t++)
            for (int leg = 0; leg < 3; leg++)
                for (int i = 0; i < q[leg].Length; i++)
                {
                    double dot = 0;
                    for (int j = 0; j < 16; j++)
                        dot += q[leg][i][j] * f[slots[t] * Width + 16 * leg + j];
                    starts[t * Width + 16 * leg + i] = (float)(dot / d);
                }
        // Keep a single unperturbed start. Mix logarithmic noise, shuffled
        // products, random replacements and entirely new decompositions.
        int[] order = Enumerable.Range(0, slots.Length).ToArray();
        for (int lane = 1; lane < count; lane++)
        {
            if (lane % 4 == 0)
                rng.Shuffle(order);
            float scale = (lane % 8) switch { 0 => MathF.Pow(10, -4 + 3 * rng.NextSingle()), 1 => .005f, 2 => .05f, 3 => .2f, _ => .1f };
            for (int t = 0; t < slots.Length; t++)
            {
                bool fresh = lane % 8 == 7 || lane % 8 >= 4 && rng.Next(slots.Length) == 0;
                for (int leg = 0; leg < 3; leg++)
                    for (int i = 0; i < q[leg].Length; i++)
                    {
                        int coord = leg * 16 + i;
                        float delta = 2 * rng.NextSingle() - 1;
                        starts[lane * stride + t * Width + coord] = fresh ? delta : starts[order[t] * Width + coord] + scale * delta;
                    }
            }
        }
        return starts;
    }

    private static unsafe float RunLocal(float[] starts, float[] target, float[] losses, int k, int x, int y, int z, int sweeps)
    {
        float ms;
        fixed (float* a = starts, b = target, c = losses)
        {
            int error = FitGroupKernel(a, b, c, k, x, y, z, losses.Length, sweeps, &ms);
            if (error != 0)
                throw new InvalidOperationException($"CUDA local fit failed ({error})");
        }
        return ms;
    }

    private static int[] LocalLeaders(float[] costs, int max)
    {
        // Keep one representative of equal single-precision losses before filling ties.
        var order = Enumerable.Range(0, costs.Length).Where(i => float.IsFinite(costs[i])).OrderBy(i => costs[i]).ToArray();
        return order.DistinctBy(i => costs[i]).Concat(order).Distinct().Take(max).ToArray();
    }
}
