using System.Runtime.InteropServices;

internal static partial class RankLineCover
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_slice_lines")]
    private static unsafe partial int Kernel(byte* data, int* output, int count, int p);

    internal sealed record Case(int P, int Axis, int[] Indices, int[] Tensor, int Limit, byte[] Packed);
    internal sealed record Result(int Count, int Rank, bool Excluded, int[]? Terms);
    private static int Cell(int a, int i, int j) => (i << (8 - 4 * a)) + ((j / 16) << (8 - 4 * ((a + 1) % 3))) + ((j % 16) << (8 - 4 * ((a + 2) % 3)));
    private sealed class Rows(int width, int p)
    {
        private readonly int[]?[] pivots = new int[width][];
        internal bool Insert(int[] v, bool update = true)
        {
            for (int i = 0; i < width; i++)
                if (v[i] != 0)
                {
                    int w = v[i];
                    if (pivots[i] is { } row)
                    {
                        for (int j = i; j < v.Length; j++)
                            v[j] = (v[j] + p * p - w * row[j]) % p;
                    }
                    else
                    {
                        if (!update)
                            return true;
                        int inv = 1;
                        while (w * inv % p != 1)
                            inv++;
                        for (int j = i; j < v.Length; j++)
                            v[j] = v[j] * inv % p;
                        pivots[i] = v;
                        return true;
                    }
                }
            return false;
        }
    }
    internal static Case? Prepare(int[] e, int p, int max)
    {
        if (e.Length != 4096 || p is not (3 or 5 or 7) || e.Any(x => (uint)x >= p))
            throw new ArgumentException();
        // Independent rows of each flattening give an injective coordinate
        // projection on its column space. These restrictions preserve ranks.
        var picks = new List<int>[] { [], [], [] };
        int a = 0;
        for (int h = 0; h < 3; h++)
        {
            var rows = new Rows(256, p);
            for (int i = 0; i < 16; i++)
            {
                var v = new int[256];
                for (int j = 0; j < 256; j++)
                    v[j] = e[Cell(h, i, j)];
                if (rows.Insert(v))
                    picks[h].Add(i);
            }
            if (picks[h].Count > picks[a].Count)
                a = h;
        }
        var x = picks[a];
        var y = picks[(a + 1) % 3];
        var z = picks[(a + 2) % 3];
        int d = x.Count, cap = max - d + 1;
        if (d == 0 || d > (p == 7 ? 8 : 10) || cap is < 1 or > 3)
            return null;
        var data = new byte[1004];
        data[0] = (byte)d;
        data[1] = (byte)y.Count;
        data[2] = (byte)z.Count;
        data[3] = (byte)cap;
        int pos = 4;
        foreach (int i in x)
            foreach (int j in y)
                foreach (int k in z)
                    data[pos++] = (byte)e[Cell(a, i, 16 * j + k)];
        return new(p, a, x.ToArray(), e, cap, data);
    }
    // A d-dimensional subspace of Fp^r admits a systematic generator.
    // Each generator uses one pivot and at most r-d nonpivot products.
    internal static unsafe Result[] Analyze(Case[] cases, bool validate = false)
    {
        int n = cases.Length;
        if (n == 0)
            return [];
        int p = cases[0].P;
        if (n > 128 || cases.Any(q => q.P != p))
            throw new ArgumentException("Mixed or oversized line batch");
        byte[] data = new byte[n * 1004];
        int[] output = new int[n * 257];
        for (int i = 0; i < n; i++)
            cases[i].Packed.CopyTo(data, i * 1004);
        fixed (byte* start = data)
        fixed (int* dest = output)
        {
            int rc = Kernel(start, dest, n, p);
            if (rc != 0)
                throw new InvalidOperationException("CUDA slice lines " + rc);
        }
        var answers = new Result[n];
        for (int i = 0; i < n; i++)
        {
            var q = cases[i];
            int d = q.Indices.Length, count = output[i * 257];
            int[] codes = output.AsSpan(i * 257 + 1, Math.Min(256, count)).ToArray();
            int end = 1;
            for (int j = 0; j < d; j++)
                end *= p;
            if (count < 0 || count > (end - 1) / (p - 1) || codes.Distinct().Count() != codes.Length ||
                codes.Any(t => t <= 0 || t >= end))
                throw new InvalidDataException("Invalid projective enumeration");
            bool recover = count is > 256 and <= 1024 && d <= 5 && q.Limit <= 2;
            if (validate || recover)
            {
                var reference = Cpu(q, end);
                if (reference.Count != count || codes.Any(t => !reference.Contains(t)))
                    throw new InvalidDataException("CUDA line mismatch");
                if (recover)
                    codes = reference.ToArray();
            }
            Array.Sort(codes);
            var span = new Rows(d, p);
            var chosen = new List<int>();
            foreach (int code in codes)
            {
                var v = new int[d];
                int x = code;
                for (int j = 0; j < d; j++)
                {
                    v[j] = x % p;
                    x /= p;
                }
                if (span.Insert(v))
                    chosen.Add(code);
                if (chosen.Count == d)
                    break;
            }
            var terms = q.Limit == 1 && chosen.Count == d ? Reconstruct(q, chosen) : null;
            bool excluded = count == codes.Length && chosen.Count < d;
            if (chosen.Count == d && q.Limit == 2)
            {
                terms = Extend(q, codes);
                excluded = terms == null && count == codes.Length;
            }
            answers[i] = new(count, chosen.Count, excluded, terms);
        }
        return answers;
    }
    private static HashSet<int> Cpu(Case q, int end)
    {
        int p = q.P, b = q.Packed[1], c = q.Packed[2];
        var result = new HashSet<int>();
        for (int code = 1; code < end; code++)
        {
            int j = 1;
            while (j <= code / p)
                j *= p;
            if (code / j != 1)
                continue;
            var span = new Rows(c, p);
            int rank = 0;
            for (int i = 0; i < b; i++)
            {
                var v = new int[c];
                int t = code;
                for (int h = 0; t > 0; h++, t /= p)
                    for (int k = 0; k < c; k++)
                        v[k] = (v[k] + t % p * q.Packed[4 + (h * b + i) * c + k]) % p;
                if (span.Insert(v) && ++rank > q.Limit)
                    break;
            }
            if (rank <= q.Limit)
                result.Add(code);
        }
        return result;
    }
    // A hyperplane in a (d+1)-term simple span is generated by the
    // simple points it contains and differences with ONE outside point X.
    // Each rank-two difference determines two planes containing X's legs.
    private static int[]? Extend(Case q, int[] codes)
    {
        int p = q.P, d = q.Indices.Length;
        var simple = new List<int>();
        var planes = new List<(int Code, int[] M, int U, int V)>();
        foreach (int code in codes)
        {
            var m = Slice(q, code);
            int u = Array.FindIndex(m, x => x != 0);
            if (u < 0)
                throw new InvalidDataException("Zero direction");
            int j = 0;
            while (j < 256 && (m[u] * m[j] - m[u / 16 * 16 + j % 16] * m[j / 16 * 16 + u % 16]) % p == 0)
                j++;
            if (j == 256)
                simple.Add(code);
            else
                planes.Add((code, m, u, j));
        }
        int[] Vector(int code)
        {
            int[] v = new int[d];
            for (int j = 0; j < d; j++)
            {
                v[j] = code % p;
                code /= p;
            }
            return v;
        }
        var span = new Rows(d, p);
        var direct = new List<int>();
        foreach (int code in simple)
            if (span.Insert(Vector(code)))
                direct.Add(code);
        if (direct.Count == d)
            return Reconstruct(q, direct);
        var groups = new Dictionary<string, List<(int Code, int Scale)>>();
        int Inv(int v)
        {
            int x = 1;
            while (x * v % p != 1)
                x++;
            return x;
        }
        foreach (var (code, m, u, v) in planes)
        {
            int a = u / 16, b = v / 16, c = u % 16, e = v % 16;
            int det = (m[u] * m[v] + p * p - m[16 * a + e] * m[16 * b + c]) % p;
            for (int left = 0; left <= p; left++)
                for (int right = 0; right <= p; right++)
                {
                    int[] x = new int[16], y = new int[16];
                    for (int j = 0; j < 16; j++)
                    {
                        x[j] = left == p ? m[16 * j + e] : (m[16 * j + c] + left * m[16 * j + e]) % p;
                        y[j] = right == p ? m[16 * b + j] : (m[16 * a + j] + right * m[16 * b + j]) % p;
                    }
                    int ix = Inv(x.First(t => t != 0)), iy = Inv(y.First(t => t != 0));
                    char[] key = new char[32];
                    for (int j = 0; j < 16; j++)
                    {
                        key[j] = (char)(x[j] = x[j] * ix % p);
                        key[16 + j] = (char)(y[j] = y[j] * iy % p);
                    }
                    int cross = (m[u] * x[b] * y[e] + m[v] * x[a] * y[c] + 2 * p * p * p -
                        m[16 * a + e] * x[b] * y[c] - m[16 * b + c] * x[a] * y[e]) % p;
                    if (cross == 0)
                        continue;
                    string k = new(key);
                    if (!groups.TryGetValue(k, out var list))
                        groups[k] = list = [];
                    list.Add((code, (p - det) * Inv(cross) % p));
                }
        }
        foreach (var (key, group) in groups)
        {
            if (group.Count + direct.Count < d)
                continue;
            var basis = new Rows(d, p);
            var chosen = direct.ToList();
            var shifts = new int[d];
            foreach (int code in direct)
                basis.Insert(Vector(code));
            foreach (var (code, scale) in group)
                if (basis.Insert(Vector(code)))
                {
                    shifts[chosen.Count] = scale;
                    chosen.Add(code);
                    if (chosen.Count == d)
                        return Reconstruct(q, chosen, key, shifts);
                }
        }
        return null;
    }
    private static int[] Slice(Case q, int code)
    {
        int[] m = new int[256];
        for (int h = 0; code != 0; h++, code /= q.P)
            for (int j = 0; j < 256; j++)
                m[j] = (m[j] + code % q.P * q.Tensor[Cell(q.Axis, q.Indices[h], j)]) % q.P;
        return m;
    }
    private static int[] Reconstruct(Case q, List<int> codes, string? extra = null, int[]? shifts = null)
    {
        int a = q.Axis, b = (a + 1) % 3, c = (a + 2) % 3, d = codes.Count, p = q.P;
        int[] f = new int[48 * (d + (extra == null ? 0 : 1))];
        if (extra != null)
            for (int j = 0; j < 16; j++)
            {
                f[48 * d + 16 * b + j] = extra[j];
                f[48 * d + 16 * c + j] = extra[j + 16];
            }
        var span = new Rows(256, p);
        for (int t = 0; t < d; t++)
        {
            var row = new int[256 + d];
            row[256 + t] = 1;
            int code = codes[t];
            for (int h = 0; code != 0; h++, code /= p)
                for (int j = 0; j < 256; j++)
                    row[j] = (row[j] + code % p * q.Tensor[Cell(a, q.Indices[h], j)]) % p;
            var factor = row.AsSpan(0, 256).ToArray();
            if (extra != null)
                for (int j = 0; j < 256; j++)
                    factor[j] = (factor[j] + shifts![t] * extra[j / 16] * extra[16 + j % 16]) % p;
            int first = Array.FindIndex(factor, 0, 256, x => x != 0);
            if (first < 0)
                throw new InvalidDataException("Zero slice");
            int inv = 1;
            while (inv * factor[first] % p != 1)
                inv++;
            for (int i = 0; i < 16; i++)
            {
                f[48 * t + 16 * b + i] = factor[16 * i + first % 16];
                f[48 * t + 16 * c + i] = factor[(first & 240) + i] * inv % p;
            }
            for (int j = 0; j < 256; j++)
                if (f[48 * t + 16 * b + j / 16] * f[48 * t + 16 * c + j % 16] % p != factor[j])
                    throw new InvalidDataException("Invalid simple lift");
            if (!span.Insert(row))
                throw new InvalidDataException("Dependent line");
        }
        for (int i = 0; i < 16; i++)
        {
            var v = new int[256 + d];
            for (int j = 0; j < 256; j++)
                v[j] = q.Tensor[Cell(a, i, j)];
            if (span.Insert(v, false))
                throw new InvalidDataException("Incomplete line span");
            for (int t = 0; t < d; t++)
                f[t * 48 + 16 * a + i] = (p - v[256 + t]) % p;
            if (extra != null)
                f[d * 48 + 16 * a + i] = Enumerable.Range(0, d).Sum(t => v[256 + t] * shifts![t]) % p;
        }
        return f;
    }
}
