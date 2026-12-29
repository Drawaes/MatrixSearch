using System.Numerics;
class Border
{
    static int run;
    static ulong Neg(ulong a) => (a << 32) | (a >> 32);
    static ulong Add(ulong a, ulong b)
    {
        ulong u = (uint)a, v = a >> 32, x = (uint)b, y = b >> 32, f = ~(x | y), g = ~(u | v);
        return (u & f) | (x & g) | (v & y) | (((v & f) | (y & g) | (u & x)) << 32);
    }
    static int Lead(ulong a) => BitOperations.TrailingZeroCount((uint)(a | (a >> 32)));
    static ulong Norm(ulong a) => ((a >> Lead(a)) & 1) == 1 ? a : Neg(a);
    static ulong Reduce(ulong a, ulong[] rows)
    {
        for (int j = 0; j < 24; j++)
        if (rows[j] != 0)
        {
            if ((a & (1UL << j)) != 0)
                a = Add(a, Neg(rows[j]));
            else if ((a & (1UL << (32 + j))) != 0)
                a = Add(a, rows[j]);
        }
        return a;
    }
    static bool Insert(ulong a, Span<ulong> rows)
    {
        while (a != 0)
        {
            int j = Lead(a);
            if (rows[j] == 0)
            { rows[j] = Norm(a); return true; }
            a = Add(a, ((a >> j) & 1) == 1 ? Neg(rows[j]) : rows[j]);
        }
        return false;
    }
    static ulong Pack(IEnumerable<int> v)
    {
        int i = 0;
        ulong a = 0;
        foreach (int x in v)
        { if (x != 0) a |= 1UL << (i + 32 * (x - 1)); i++; }
        return a;
    }
    static ulong[] Lines(int n)
    {
        var list = new List<ulong>();
        for (int i = 1; i < Math.Pow(3, n); i++)
        {
            int y = i;
            ulong v = 0;
            for (int j = 0; j < n; j++, y /= 3)
            if (y % 3 != 0)
                v |= 1UL << (j + 32 * (y % 3 - 1));
            if (v == Norm(v))
                list.Add(v);
        }
        return list.ToArray();
    }
    static readonly ulong[] types = Lines(3);

    static ulong Minus(ulong x, ulong y) => Add(x, Neg(y));
    static int At(ulong a, int i) => (int)((a >> i & 1) + 2 * (a >> (32 + i) & 1));
    static ulong Scale(ulong x, int k) => k == 0 ? 0 : k == 1 ? x : Neg(x);
    static ulong Mul(ulong z, ulong[] rows)
    {
        ulong w = 0;
        for (int i = 0; i < rows.Length; i++)
            w = Add(w, Scale(rows[i], At(z, i)));
        return w;
    }
    static ulong[] Kernel(ulong[] matrix)
    {
        ulong[] piv = new ulong[8], map = new ulong[8];
        List<ulong> result = [];
        for (int i = 0; i < matrix.Length; i++)
        {
            ulong a = matrix[i], v = 1UL << i;
            while (a != 0)
            {
                int j = Lead(a);
                if (At(a, j) == 2)
                { a = Neg(a); v = Neg(v); }
                if (piv[j] == 0)
                { piv[j] = a; map[j] = v; break; }
                a = Minus(a, piv[j]);
                v = Minus(v, map[j]);
            }
            if (a == 0)
                result.Add(v);
        }
        return result.ToArray();
    }
    static IEnumerable<ulong[]> Enumerate(ulong[] stacked, int d, int y)
    {
        ulong[] piv = new ulong[24];
        foreach (var row in stacked)
            Insert(row, piv);
        yield return new ulong[d];
        if (d == 0)
            yield break;
        int[] free = Enumerable.Range(0, y).Concat(Enumerable.Range(8, y)).Where(i => piv[i] == 0).ToArray();
        for (int h = 1; h <= d; h++)
        {
            for (int mask = 0; mask < (1 << free.Length); mask++)
            {
                if (BitOperations.PopCount((uint)mask) != h)
                    continue;
                var indices = Enumerable.Range(0, free.Length).Where(k => (mask >> k & 1) != 0).ToArray();
                var cells = (from i in Enumerable.Range(0, h)
                             from j in Enumerable.Range(0, free.Length)
                             where j > indices[i] && (mask >> j & 1) == 0
                             select (i, j)).ToArray();
                int choices = (int)Math.Pow(3, cells.Length);
                for (int n = 0; n < choices; n++)
                {
                    var rows = new ulong[d];
                    for (int i = 0; i < h; i++)
                        rows[i] = 1UL << free[indices[i]];
                    int t = n;
                    foreach (var (i, j) in cells)
                    {
                        if (t % 3 != 0)
                            rows[i] |= 1UL << (free[j] + 32 * (t % 3 - 1));
                        t /= 3;
                    }
                    yield return rows;
                }
            }
        }
    }
    static string? Find(ulong[][] K, ulong[] rows, int x, int y, int[] mult, bool transpose, Random rng)
    {
        int m = rows.Length;
        var types = Enumerable.Range(0, 4).SelectMany(i => Enumerable.Repeat(i, mult[i])).OrderBy(i => K[i].Length).ToArray();
        ulong[][] choices = K.Select(k => Lines(k.Length).Select(z => Mul(z, k)).Where(z => Mul(z, rows) != 0).ToArray()).ToArray();
        int attempts = 16;
        for (int attempt = 0; attempt < attempts; attempt++)
        {
            ulong[] piv = new ulong[24], za = new ulong[m];
            int t = 0;
            foreach (int type in types)
            {
                var list = choices[type];
                int idx = rng.Next(list.Length);
                for (int j = 0; j < list.Length; j++)
                {
                    ulong z = list[(j + idx) % list.Length];
                    if (Insert(z, piv))
                    { za[t++] = z; break; }
                }

            }
            if (t != m)
                continue;
            var zz = za.ToArray();
            var inv = Enumerable.Range(0, m).Select(i => 1UL << i).ToArray();
            for (int i = 0; i < m; i++)
            {
                int j = Array.FindIndex(zz, i, v => At(v, i) != 0);
                (zz[i], zz[j]) = (zz[j], zz[i]);
                (inv[i], inv[j]) = (inv[j], inv[i]);
                if (At(zz[i], i) == 2)
                { zz[i] = Neg(zz[i]); inv[i] = Neg(inv[i]); }
                for (int k = 0; k < m; k++)
                if (k != i)
                {
                    int f = At(zz[k], i);
                    zz[k] = Minus(zz[k], Scale(zz[i], f));
                    inv[k] = Minus(inv[k], Scale(inv[i], f));
                }
            }
            ulong[] L = new ulong[m], R = new ulong[m];
            for (int j = 0; j < m; j++)
            {
                L[j] = Pack(inv.Take(x).Select(v => At(v, j)));
                ulong z = Mul(za[j], rows);
                R[j] = types[j] == 0 ? z >> 8 : z & 0xff000000ffUL;
                if (R[j] == 0)
                    throw new Exception("zero right leg");
            }
            if (L.Contains(0UL))
                continue;
            return string.Join(';', Enumerable.Range(0, m).OrderBy(j => types[j]).Select(j => transpose ? R[j] + ":" + L[j] : L[j] + ":" + R[j]));
        }
        if (m - x == 1)
        {
            // No projected column is zero iff at least two of the dual
            // rows involve the added coordinate.
            for (int i = 0; i < 4; i++)
            for (int j = i; j < 4; j++)
            {
                if (mult[i] == 0 || mult[j] < (j == i ? 2 : 1))
                    continue;
                foreach (var u in choices[i])
                if (At(u, x) != 0)
                    foreach (var v in choices[j])
                    if (At(v, x) != 0 && v != u)
                    {
                        bool possible = true;
                        for (int mask = 1; mask <= 15; mask++)
                        {
                            var piv = new ulong[24];
                            Insert(u, piv);
                            Insert(v, piv);
                            int rank = 0, need = 0;
                            for (int k = 0; k < 4; k++)
                            if ((mask >> k & 1) != 0 && mult[k] != 0)
                            {
                                need += mult[k] - (k == i ? 1 : 0) - (k == j ? 1 : 0);
                                foreach (var z in K[k])
                                if (Insert(z, piv))
                                    rank++;
                            }
                            if (rank < need)
                            { possible = false; break; }
                        }
                        if (possible)
                            return null;
                    }
            }
            return "impossible";
        }
        return null;
    }
    const ulong Mask = 0xff000000ffUL;
    static IEnumerable<string> Solve(string[][] group)
    {
        int m = int.Parse(group[0][2]), x = int.Parse(group[0][3]), y = int.Parse(group[0][4]);
        var text = group[0][6];
        bool trans = x < y;
        int Dim(int i, int a, int j) => text[(i * 2 + a) * y + j] - '0';
        ulong[] initial = Enumerable.Range(0, Math.Max(x, y)).Select(i => Pack(Enumerable.Range(0, 16).Select(k => k % 8 >= Math.Min(x, y) ? 0 : trans ? Dim(k % 8, k / 8, i) : Dim(i, k / 8, k % 8)))).ToArray();
        if (trans)
            (x, y) = (y, x);
        var groups = group.GroupBy(t => t[5]).ToArray();
        var mult = groups.Select(g => g.Key.Select(c => c - '0').ToArray()).ToArray();
        string?[] result = new string?[groups.Length];
        bool[] feasible = new bool[groups.Length];
        var rng = new Random(int.Parse(group[0][0]) + 715 + run * 131);
        int tries = 0;
        foreach (var extra in Enumerate(initial, m - x, y).OrderBy(_ => rng.Next()))
        {
            tries++;
            ulong[] rows = [.. initial, .. extra];
            var P = rows.Select(z => z & Mask).ToArray();
            var Q = rows.Select(z => (z >> 8) & Mask).ToArray();
            ulong[] piv = new ulong[24];
            int rank = 0;
            foreach (var u in P.Concat(Q))
            if (Insert(u, piv))
                rank++;
            if (rank < y)
                continue;
            var K = new[] { Kernel(P), Kernel(Q), Kernel(P.Zip(Q, Add).ToArray()), Kernel(P.Zip(Q, Minus).ToArray()) };
            int[] cap = new int[16];
            for (int i = 0; i < 4; i++)
                cap[1 << i] = K[i].Any(z => Mul(z, rows) != 0) ? K[i].Length : 0;
            for (int n = 0; n < groups.Length; n++)
            {
                if (result[n] != null)
                    continue;
                var f = mult[n];
                bool ok = true;
                for (int i = 0; i < 4; i++)
                if (f[i] > cap[1 << i])
                    ok = false;
                if (!ok)
                    continue;
                for (int mask = 3; mask < 16; mask++)
                {
                    if ((mask & (mask - 1)) == 0)
                        continue;
                    Array.Clear(piv);
                    rank = 0;
                    int need = 0;
                    for (int i = 0; i < 4; i++)
                    if ((mask >> i & 1) != 0 && f[i] > 0)
                    {
                        need += f[i];
                        foreach (var u in K[i])
                        if (Insert(u, piv))
                            rank++;
                    }
                    if (need > rank)
                    { ok = false; break; }
                }
                if (!ok)
                    continue;
                var witness = Find(K, rows, x, y, f, trans, rng);
                if (witness == "impossible")
                    continue;
                feasible[n] = true;
                result[n] = witness;
            }
            if (result.All(z => z != null))
                break;
        }
        for (int n = 0; n < groups.Length; n++)
        foreach (var row in groups[n])
            yield return $"{row[0]},{row[1]},{m},{m - x},{tries},{result[n] ?? (feasible[n] ? "open" : "excluded")}";
    }
    static void Main(string[] args)
    {
        Directory.SetCurrentDirectory(args[0]);
        for (run = 1; run <= 3; run++)
        {
            var groups = File.ReadAllLines("profiles.csv").Select(l => l.Split(',')).GroupBy(r => r[2] + ":" + r[3] + ":" + r[4] + ":" + r[6]).ToArray();
            Console.WriteLine($"Groups {groups.Length}");
            using var dest = new StreamWriter($"variants{run}.csv");
            int done = 0;
            foreach (var g in groups)
            {
                foreach (var line in Solve(g.ToArray()))
                    dest.WriteLine(line);
                if (++done % 100 == 0)
                    Console.WriteLine(done);
            }
        }
    }
}
