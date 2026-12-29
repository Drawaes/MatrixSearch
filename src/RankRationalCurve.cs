// Fix one leg of a verified 48-product decomposition. Remove independent
// term scalings and the internal GL4 action before solving for the first
// and second Taylor coefficients of the other two legs over Fp.
internal static class RankRationalCurve
{
    internal sealed record Result(int Dimension, int Gauge, int Directions, int Poles, int Evaluated, int Linear,
        int Rational, List<int[]> Points, int Baseline = 0, int Infinity = 0, int Extra = 0);
    private sealed class Echelon(int width, int p)
    {
        private readonly (int Col, int Val)[]?[] pivots = new (int, int)[width][];
        internal int Count;
        internal IEnumerable<int> Indices => Enumerable.Range(0, width).Where(i => pivots[i] != null);
        internal void Add(int[] v)
        {
            for (int i = 0; i < width; i++)
            {
                int a = v[i] % p;
                if (a == 0)
                    continue;
                if (pivots[i] is { } prev)
                {
                    int z = p - a;
                    foreach (var (j, y) in prev)
                        v[j] += z * y;
                }
                else
                {
                    int inv = Inverse(a, p);
                    var terms = new List<(int, int)>();
                    for (int j = i + 1; j < width; j++)
                    {
                        int m = v[j] * inv % p;
                        if (m != 0)
                            terms.Add((j, m));
                    }
                    pivots[i] = terms.ToArray();
                    Count++;
                    return;
                }
            }
        }
        internal void Solve(int[] v, int n)
        {
            for (int i = n - 1; i >= 0; i--)
                if (pivots[i] is { } row)
                {
                    int sum = 0;
                    foreach (var (col, m) in row)
                        sum += m * v[col];
                    v[i] = (p - sum % p) % p;
                }
        }
        internal List<int[]> Kernel(int cap)
        {
            var output = new List<int[]>();
            for (int i = 0; i < width && output.Count < cap; i++)
                if (pivots[i] == null)
                {
                    var v = new int[width];
                    v[i] = 1;
                    Solve(v, width);
                    output.Add(v);
                }
            return output;
        }
    }
    private static int Inverse(int a, int p)
    {
        for (int i = 1; i < p; i++)
            if (i * a % p == 1)
                return i;
        throw new InvalidDataException("Singular element");
    }
    // Each pair spans a projective pencil on each of the three legs.
    // Count ranks, sorting over modes, neighbors and products. Unequal
    // profiles exclude permutation, reciprocal rescaling, transposition,
    // mode rotation, and invertible changes of matrix bases.
    internal static string Profile(int[] terms, int p)
    {
        int Rank(Span<int> v)
        {
            int r = 0;
            for (int j = 0; j < 4; j++)
            {
                int k = r;
                while (k < 4 && v[k * 4 + j] == 0)
                    k++;
                if (k == 4)
                    continue;
                for (int h = j; h < 4; h++)
                    (v[k * 4 + h], v[r * 4 + h]) = (v[r * 4 + h], v[k * 4 + h]);
                int inv = Inverse(v[r * 4 + j], p);
                for (k = r + 1; k < 4; k++)
                {
                    int m = inv * v[k * 4 + j] % p;
                    for (int h = j; h < 4; h++)
                        v[k * 4 + h] = (v[k * 4 + h] + p * p - m * v[r * 4 + h]) % p;
                }
                r++;
            }
            return r;
        }
        int count = terms.Length / 48;
        var signatures = new ulong[count, count];
        Span<int> m = stackalloc int[16], hist = stackalloc int[5], keys = stackalloc int[3];
        for (int i = 0; i < count; i++)
            for (int j = 0; j <= i; j++)
            {
                for (int a = 0; a < 3; a++)
                {
                    hist.Clear();
                    int x = i * 48 + 16 * a, y = j * 48 + 16 * a;
                    for (int t = 0; t <= (i == j ? 0 : p); t++)
                    {
                        for (int k = 0; k < 16; k++)
                            m[k] = t == p ? terms[y + k] : (terms[x + k] + t * terms[y + k]) % p;
                        hist[Rank(m)]++;
                    }
                    int key = 0;
                    for (int k = 0; k < 5; k++)
                        key = 10 * key + hist[k];
                    keys[a] = key;
                }
                keys.Sort();
                signatures[i, j] = signatures[j, i] = ((ulong)keys[0] * 100000 + (uint)keys[1]) * 100000 + (uint)keys[2];
            }
        var profiles = new string[count];
        for (int i = 0; i < count; i++)
        {
            var row = Enumerable.Range(0, count).Select(j => signatures[i, j]).Order().ToArray();
            profiles[i] = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
                System.Runtime.InteropServices.MemoryMarshal.AsBytes(row.AsSpan())));
        }
        Array.Sort(profiles, StringComparer.Ordinal);
        return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
            System.Text.Encoding.ASCII.GetBytes(string.Concat(profiles))));
    }

    internal static Result Walk(int[] parent, int p, int axis, Random rng, int mode = 0, bool extend = false)
    {
        const int rank = 48, n = rank * 32;
        if (p is not (3 or 5 or 7) || parent.Length != 48 * rank || parent.Any(x => x < 0 || x >= p) || axis is < 0 or > 2)
            throw new ArgumentException("Invalid chart");
        int a = 16 * axis, b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
        var f = parent;
        int[] order = Enumerable.Range(0, n).ToArray();
        if (mode == 1)
            rng.Shuffle(order);
        if (mode == 2)
            Array.Reverse(order);
        int B(int t, int j) => order[32 * t + j];
        int C(int t, int j) => order[32 * t + 16 + j];
        var gauge = new Echelon(n, p);
        for (int t = 0; t < rank; t++)
        {
            int[] row = new int[n];
            for (int i = 0; i < 16; i++)
            {
                row[B(t, i)] = f[48 * t + b + i];
                row[C(t, i)] = p - f[48 * t + c + i];
            }
            gauge.Add(row);
        }
        for (int i = 0; i < 4; i++)
            for (int h = 0; h < 4; h++)
            {
                int[] row = new int[n];
                for (int t = 0; t < rank; t++)
                    for (int k = 0; k < 4; k++)
                    {
                        row[B(t, 4 * k + h)] = f[48 * t + b + 4 * k + i];
                        row[C(t, 4 * i + k)] = p - f[48 * t + c + 4 * h + k];
                    }
                gauge.Add(row);
            }
        var anchors = gauge.Indices.ToArray();
        var active = Enumerable.Range(0, 16).Select(i => Enumerable.Range(0, rank).Where(t => f[t * 48 + a + i] != 0).ToArray()).ToArray();
        Echelon Equations(List<int[]> dirs)
        {
            var sys = new Echelon(n + dirs.Count, p);
            var r = new int[n + dirs.Count];
            foreach (int idx in anchors)
            {
                Array.Clear(r);
                r[idx] = 1;
                sys.Add(r);
            }
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        Array.Clear(r);
                        int sum = 0;
                        foreach (int t in active[i])
                        {
                            int u = B(t, j), v = C(t, k);
                            int x = f[t * 48 + a + i], y = f[t * 48 + b + j], z = f[t * 48 + c + k];
                            r[u] = x * z;
                            r[v] = x * y;
                            sum += x * y * z;
                            for (int d = 0; d < dirs.Count; d++)
                                r[n + d] += x * dirs[d][u] * dirs[d][v];
                        }
                        if (sum % p != (i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? 1 : 0))
                            throw new InvalidDataException("Inexact parent");
                        sys.Add(r);
                    }
            return sys;
        }
        var jac = Equations([]);
        int dimension = n - jac.Count;
        var points = new List<int[]>();
        int poles = 0, tries = 0, linear = 0, rational = 0, baseline = 0, infinity = 0, extra = 0;
        var dirs = jac.Kernel(5);
        Result Done() => new(dimension, gauge.Count, dirs.Count, poles, tries, linear, rational, points, baseline, infinity, extra);
        if (dimension == 0 || dimension > 16)
            return Done();
        for (int i = 0; i < dimension && i < 4; i++)
            for (int j = 0; j < i; j++)
                for (int m = 1; m < p && dirs.Count < 20; m++)
                    dirs.Add(dirs[i].Zip(dirs[j], (x, y) => (x + m * y) % p).ToArray());
        var aug = Equations(dirs);
        var obstructed = new bool[dirs.Count];
        foreach (int idx in aug.Indices.Where(i => i >= n))
        {
            for (int d = 0; d < dirs.Count; d++)
            {
                var v = new int[n + dirs.Count];
                v[n + d] = 1;
                aug.Solve(v, idx + 1);
                if (v[idx] != (idx == n + d ? 1 : 0))
                    obstructed[d] = true;
            }
        }
        // In dimension two, adding a multiple of the velocity to the
        // acceleration just reparametrizes the same projective line.
        // Vary the independent acceleration and evaluate infinity too.
        for (int pass = 0; pass <= (extend ? 1 : 0); pass++)
            for (int d = 0; d < dirs.Count; d++)
            {
                int[] u = dirs[d], w = new int[n + dirs.Count];
                w[n + d] = 1;
                aug.Solve(w, n);
                int[] other = dirs[dimension == 2 && d == 0 ? 1 : 0];
                for (int shift = 0; shift < (pass == 1 && dimension == 2 ? p : 1); shift++)
                    for (int t = pass == 1 && shift == 0 ? p : 1; t <= (pass == 0 ? p - 1 : p); t++)
                        for (int method = pass; method < 2; method++)
                        {
                            if (method == 1 && obstructed[d])
                                continue;
                            bool pole = false;
                            var candidate = f.ToArray();
                            for (int j = 0; j < n; j++)
                            {
                                int h = order[j], inc = u[h] * t;
                                if (method == 1)
                                {
                                    int acc = (w[h] + shift * other[h]) % p;
                                    if (u[h] == 0 && acc != 0)
                                    {
                                        pole = true;
                                        break;
                                    }
                                    if (u[h] == 0)
                                        continue;
                                    int denom = t == p ? (p - acc) % p : (u[h] + p * p - t * acc) % p;
                                    if (denom == 0)
                                    {
                                        pole = true;
                                        break;
                                    }
                                    inc = (t == p ? 1 : t) * u[h] * u[h] * Inverse(denom, p);
                                }
                                int col = j / 32 * 48 + (j % 32 < 16 ? b : c) + j % 16;
                                candidate[col] = (candidate[col] + inc) % p;
                            }
                            if (pole)
                            {
                                poles++;
                                continue;
                            }
                            tries++;
                            bool exact = true;
                            for (int i = 0; i < 16 && exact; i++)
                                for (int j = 0; j < 16 && exact; j++)
                                    for (int k = 0; k < 16; k++)
                                    {
                                        int sum = 0;
                                        foreach (int r in active[i])
                                            sum += candidate[r * 48 + a + i] * candidate[r * 48 + b + j] * candidate[r * 48 + c + k];
                                        if (sum % p != (i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? 1 : 0))
                                        {
                                            exact = false;
                                            break;
                                        }
                                    }
                            if (!exact || candidate.AsSpan().SequenceEqual(f))
                                continue;
                            if (method == 0)
                                linear++;
                            else
                                rational++;
                            if (!points.Any(y => candidate.AsSpan().SequenceEqual(y)))
                            {
                                if (pass == 0)
                                    baseline++;
                                else if (t == p)
                                    infinity++;
                                else
                                    extra++;
                                points.Add(candidate);
                            }
                        }
            }
        return Done();
    }
}
