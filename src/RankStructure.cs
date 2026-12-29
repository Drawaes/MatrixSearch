internal static partial class RankGpu
{
    private static ulong MixGroup(ulong x)
    {
        unchecked
        {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9UL;
            x ^= x >> 27;
            return (x ^ (x >> 31)) * 0x94d049bb133111ebUL;
        }
    }

    // Mark the movable terms. The support of tr(U_i V_j W_k) is invariant
    // under simultaneous basis changes and nonzero reciprocal leg scaling.
    // Two rounds of vertex coloring retain incidence beyond simple degrees.
    private static ulong StructureKey(int[] f, int d, int[] movable)
    {
        int n = f.Length / Width;
        ulong[] colors = new ulong[n];
        long inv = Inverse(d * d * d);
        List<(int I, int J, int K)> edges = [];
        Span<int> uv = stackalloc int[16];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                uv.Clear();
                for (int row = 0; row < 4; row++)
                    for (int k = 0; k < 4; k++)
                    {
                        int x = f[i * Width + row * 4 + k];
                        if (x == 0)
                            continue;
                        for (int col = 0; col < 4; col++)
                            uv[4 * col + row] += x * f[j * Width + 16 + 4 * k + col];
                    }
                if (!uv.ContainsAnyExcept(0))
                    continue;
                for (int k = 0; k < n; k++)
                {
                    int trace = 0;
                    for (int m = 0; m < 16; m++)
                        trace += uv[m] * f[k * Width + 32 + m];
                    if (trace == 0)
                        continue;
                    edges.Add((i, j, k));
                    if (i == j && j == k)
                        colors[i] = (ulong)Mod(trace * inv, Prime);
                }
            }
        foreach (int t in movable)
            colors[t] |= 1UL << 40;
        unchecked
        {
            for (int sweep = 0; sweep < 2; sweep++)
            {
                ulong[] next = Array.ConvertAll(colors, v => MixGroup(v + 31));
                foreach (var (i, j, k) in edges)
                {
                    ulong h = MixGroup(colors[i] + 17 * colors[j] + 113 * colors[k] +
                        (i == j ? 2UL : 0) + (j == k ? 4UL : 0) + (k == i ? 8UL : 0) + 1);
                    next[i] += h;
                    next[j] += h * 19;
                    next[k] += h * 137;
                }
                colors = next;
            }
            Array.Sort(colors);
            ulong hash = 0x7354525543540000UL + (uint)movable.Length;
            foreach (ulong c in colors)
                hash = MixGroup(hash + c);
            return hash;
        }
    }

    // Reciprocal leg scalings cancel in a product of three cyclic traces.
    // Compare both orientations and sort, independently of term labels.
    private static ulong WeightedTraceKey(int[] f, int d)
    {
        int n = f.Length / Width;
        long inv = Inverse(d * d * d);
        var traces = new int[n * n * n];
        Span<int> uv = stackalloc int[16];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                uv.Clear();
                for (int x = 0; x < 16; x++)
                {
                    int v = f[i * Width + x];
                    if (v == 0)
                        continue;
                    for (int k = 0; k < 4; k++)
                        uv[4 * k + x / 4] += v * f[j * Width + 16 + 4 * (x % 4) + k];
                }
                if (!uv.ContainsAnyExcept(0))
                    continue;
                for (int k = 0; k < n; k++)
                {
                    long sum = 0;
                    for (int x = 0; x < 16; x++)
                        sum += (long)uv[x] * f[k * Width + 32 + x];
                    traces[(i * n + j) * n + k] = Mod(sum * inv, Prime);
                }
            }
        int Cycle(int a, int b, int c) => (int)((long)traces[(a * n + b) * n + c] * traces[(b * n + c) * n + a] % Prime *
                traces[(c * n + a) * n + b] % Prime);
        List<ulong> labels = [];
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++)
                for (int k = j; k < n; k++)
                {
                    int x = Cycle(i, j, k), y = Cycle(i, k, j);
                    if (x != 0 || y != 0)
                        labels.Add(((ulong)Math.Max(x, y) << 24) + (uint)Math.Min(x, y));
                }
        labels.Sort();
        return labels.Aggregate((ulong)n, (v, x) => MixGroup(v ^ x));
    }

    private static bool NewStructure(Progress h, int[] f, int d, int[] movable, ulong coordinate = 0)
    {
        ulong key = StructureKey(f, d, movable);
        if (coordinate != 0)
            key = MixGroup(key ^ coordinate);
        bool fresh = h.Index == null ? h.Tested.Add(key) : h.Index.Insert(f.Length / Width, key);
        if (fresh)
        {
            if (h.Index != null)
                h.Archived++;
            h.UniqueStructures++;
        }
        else
            h.StructureRepeats++;
        return fresh;
    }

    // Compose independent elementary GL(4) operations around the trace,
    // optionally cycling and transposing the factors in reverse order.
    private static int[]? CompoundControl(double[]? source, Random rng, out int d)
    {
        d = 16;
        var baseGrid = RepairControl(source, 0, out int denominator);
        if (baseGrid == null)
            return null;
        int[] f = new int[baseGrid.Length];
        bool reverse = rng.Next(2) == 1;
        int shift = rng.Next(3);
        for (int t = 0; t < f.Length; t += Width)
            for (int l = 0; l < 3; l++)
                for (int i = 0; i < 16; i++)
                    f[t + 16 * l + i] = baseGrid[t + 16 * ((shift + (reverse ? 3 - l : l)) % 3) + (reverse ? 4 * (i % 4) + i / 4 : i)] * (d / denominator);
        int changes = rng.Next(2, 7);
        for (int m = 0; m < changes; m++)
        {
            int axis = rng.Next(3), a = rng.Next(4), b = (a + 1 + rng.Next(3)) % 4, sign = 2 * rng.Next(2) - 1;
            for (int t = 0; t < f.Length; t += Width)
                for (int i = 0; i < 4; i++)
                {
                    int u = t + 16 * axis, v = t + 16 * ((axis + 1) % 3);
                    f[u + 4 * i + b] += sign * f[u + 4 * i + a];
                    f[v + 4 * a + i] -= sign * f[v + 4 * b + i];
                }
        }
        for (int t = 0; t < f.Length; t += Width)
            for (int l = 0; l < 2; l++)
            {
                int start = t + 16 * l;
                while (f.AsSpan(start, 16).ContainsAnyExceptInRange(-d, d))
                {
                    for (int i = 0; i < 16; i++)
                    {
                        if ((f[start + i] & 1) != 0)
                            return null;
                        f[start + i] /= 2;
                        f[t + 32 + i] *= 2;
                    }
                }
            }
        if (f.Any(v => Math.Abs(v) > 1024) || !HasProducts(f) || GridResidual(f, d).Any(v => v != 0))
            return null;
        return f;
    }
}
