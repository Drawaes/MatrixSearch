internal static class RankPencilTail
{
    // Store rows in jagged arrays. Eliminate modulo a prime, retaining pivot positions.
    private static int[] Reduce(int[][] rows, int p, int columns)
    {
        var pivots = new List<int>();
        for (int k = 0; k < columns && pivots.Count < rows.Length; k++)
        {
            int j = pivots.Count, i = j;
            while (i < rows.Length && rows[i][k] == 0)
                i++;
            if (i == rows.Length)
                continue;
            (rows[i], rows[j]) = (rows[j], rows[i]);
            int[] pivot = rows[j];
            int inverse = 1;
            while (pivot[k] * inverse % p != 1)
                inverse++;
            for (int z = k; z < pivot.Length; z++)
                pivot[z] = pivot[z] * inverse % p;
            for (i = 0; i < rows.Length; i++)
            {
                if (i == j || rows[i][k] == 0)
                    continue;
                var row = rows[i];
                int v = p - row[k];
                for (int z = k; z < row.Length; z++)
                    row[z] = (row[z] + v * pivot[z]) % p;
            }
            pivots.Add(k);
        }
        return pivots.ToArray();
    }

    private static int[][]? Inv(int[][] a, int p)
    {
        int n = a.Length;
        var r = a.Select((v, i) => v.Concat(Enumerable.Range(0, n).Select(j => i == j ? 1 : 0)).ToArray()).ToArray();
        return Reduce(r, p, n).Length == n ? r.Select(v => v[n..]).ToArray() : null;
    }
    private static int[][] Mul(int[][] a, int[][] b, int p)
    {
        var result = new int[a.Length][];
        for (int i = 0; i < a.Length; i++)
        {
            var row = result[i] = new int[b[0].Length];
            for (int k = 0; k < b.Length; k++)
            {
                int v = a[i][k];
                if (v == 0)
                    continue;
                for (int j = 0; j < row.Length; j++)
                    row[j] += v * b[k][j];
            }
            for (int j = 0; j < row.Length; j++)
                row[j] %= p;
        }
        return result;
    }
    private static int[][] T(int[][] a) => Enumerable.Range(0, a[0].Length).Select(j => a.Select(v => v[j]).ToArray()).ToArray();
    // Split a common invariant subspace into ordinary eigenspaces. A repeated
    // eigenvalue need not be an obstruction. All other slices must still act.
    private static IEnumerable<int[][]> Split(int[][] m, int[][] space, int p)
    {
        int n = space[0].Length;
        var action = Mul(m, space, p);
        for (int v = 0; v < p; v++)
        {
            int[][] rows = new int[action.Length][];
            for (int i = 0; i < rows.Length; i++)
            {
                var row = rows[i] = new int[n];
                for (int j = 0; j < n; j++)
                    row[j] = (action[i][j] + (p - v) * space[i][j]) % p;
            }
            var piv = Reduce(rows, p, n);
            if (piv.Length == n)
                continue;
            if (piv.Length == 0)
            {
                yield return space;
                yield break;
            }
            int[] free = Enumerable.Range(0, n).Except(piv).ToArray();
            var q = new int[n][];
            for (int j = 0; j < n; j++)
                q[j] = new int[free.Length];
            for (int j = 0; j < free.Length; j++)
            {
                q[free[j]][j] = 1;
                for (int k = 0; k < piv.Length; k++)
                    q[piv[k]][j] = (p - rows[k][free[j]]) % p;
            }
            yield return Mul(space, q, p);
        }
    }

    // Extract a nonzero Cauchy-Binet minor by determinant deletion and contraction.
    // M is the inverse on the remaining quotient. An included term projects it
    // along both legs. A deleted term uses the rank-one inverse update.
    internal static int[]? SelectMinor(int[] x, int p, int[] z, Random rng)
    {
        if (p is not (3 or 5 or 7 or 101) || x.Length % 48 != 0 || z.Length != 16)
            throw new ArgumentException();
        int r = x.Length / 48;
        var v = new int[r];
        var h = Enumerable.Range(0, 16).Select(_ => new int[16]).ToArray();
        for (int t = 0; t < r; t++)
        {
            for (int k = 0; k < 16; k++)
                v[t] += x[48 * t + 32 + k] * z[k];
            v[t] %= p;
            if (v[t] == 0)
                continue;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    h[i][j] = (h[i][j] + v[t] * x[48 * t + i] * x[48 * t + 16 + j]) % p;
        }
        var m = Inv(h, p);
        if (m == null)
            return null;
        var indices = Enumerable.Range(0, r).Where(i => v[i] != 0).ToArray();
        rng.Shuffle(indices);
        var chosen = new List<int>();
        int[] u = new int[16], w = new int[16];
        foreach (int i in indices)
        {
            int offset = 48 * i;
            int s = 0;
            for (int j = 0; j < 16; j++)
            {
                int a = 0, b = 0;
                for (int k = 0; k < 16; k++)
                {
                    a += m[j][k] * x[offset + k];
                    b += x[offset + 16 + k] * m[k][j];
                }
                u[j] = a % p;
                w[j] = b % p;
                s += u[j] * x[offset + 16 + j];
            }
            s = s * v[i] % p;
            bool keep = s == 1 || s != 0 && rng.Next(2) == 0;
            if (keep)
                chosen.Add(i);
            if (chosen.Count == 16)
                return chosen.ToArray();
            int d = keep ? p - s : 1 + p - s;
            int f = 1;
            while (d * f % p != v[i])
                f++;
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                    m[j][k] = (m[j][k] + f * u[j] * w[k]) % p;
        }
        throw new InvalidDataException("Incomplete determinant minor");
    }

    // Given a contraction E(z) of rank n, test exact simultaneous splitting of
    // n independent row and column factors. Return only fully recomposed answers.
    internal static int[]? Recover(int[] e, int p, int n, int[] z, out int stage)
    {
        if (p is not (3 or 5 or 7 or 101) || n < 1 || n > 16 || e.Length != 4096 || z.Length != 16)
            throw new ArgumentException();
        stage = 0;
        int[][] h = new int[16][];
        for (int i = 0; i < 16; i++)
        {
            h[i] = new int[16];
            for (int j = 0; j < 16; j++)
            {
                int sum = 0;
                for (int k = 0; k < 16; k++)
                    sum += z[k] * e[256 * i + 16 * j + k];
                h[i][j] = sum % p;
            }
        }
        var col = Reduce(h.Select(v => v.ToArray()).ToArray(), p, 16);
        if (col.Length != n)
        {
            if (col.Length > n)
                stage = -1;
            return null;
        }
        stage = 1;
        var row = Reduce(T(h), p, 16);
        var sub = row.Select(i => col.Select(j => h[i][j]).ToArray()).ToArray();
        var inv = Inv(sub, p)!;
        var left = Mul(h.Select(r => col.Select(j => r[j]).ToArray()).ToArray(), inv, p);
        var right = row.Select(i => h[i]).ToArray();
        List<int[][]> spaces = [Enumerable.Range(0, n).Select(i => Enumerable.Range(0, n).Select(j => i == j ? 1 : 0).ToArray()).ToArray()];
        var slices = new int[16][][];
        for (int k = 0; k < 16; k++)
        {
            var m = slices[k] = Mul(row.Select(i => col.Select(j => e[256 * i + 16 * j + k]).ToArray()).ToArray(), inv, p);
            var check = Mul(Mul(left, m, p), right, p);
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    if (check[i][j] != e[256 * i + 16 * j + k])
                        return null;
        }
        stage = 2;
        foreach (var m in slices)
        {
            spaces = spaces.SelectMany(s => Split(m, s, p)).ToList();
            if (spaces.Sum(s => s[0].Length) != n)
                return null;
            if (spaces.Count == n)
                break;
        }
        stage = 3;
        var basis = Enumerable.Range(0, n).Select(i => spaces.SelectMany(v => v[i]).ToArray()).ToArray();
        var binv = Inv(basis, p);
        if (binv == null)
            return null;
        var a = T(Mul(left, basis, p));
        var b = Mul(binv, right, p);
        var terms = new int[48 * n];
        for (int t = 0; t < n; t++)
        {
            a[t].CopyTo(terms, 48 * t);
            b[t].CopyTo(terms, 48 * t + 16);
        }
        for (int k = 0; k < 16; k++)
        {
            var y = Mul(Mul(binv, slices[k], p), basis, p);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    if (i != j && y[i][j] != 0)
                        return null;
                    if (i == j)
                        terms[48 * i + 32 + k] = y[i][i];
                }
        }
        stage = 4;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                {
                    int v = 0;
                    for (int t = 0; t < n; t++)
                        v += terms[48 * t + i] * terms[48 * t + 16 + j] * terms[48 * t + 32 + k];
                    if (v % p != e[256 * i + 16 * j + k])
                        return null;
                }
        stage = 5;
        return terms;
    }
}
