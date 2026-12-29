using System.Numerics;

internal static class RankPairEquations
{
    internal static int[][] Independent(IEnumerable<int[]> source, int p)
    {
        var pivots = new int[64][];
        List<int[]> result = [];
        foreach (var v in source)
        {
            var x = v.ToArray();
            for (int j = 0; j < 64; j++)
            {
                if (x[j] == 0)
                    continue;
                if (pivots[j] is { } y)
                {
                    int a = x[j];
                    for (int k = j; k < 64; k++)
                        x[k] = (x[k] + (p - a) * y[k]) % p;
                    continue;
                }
                int inv = 1;
                while (x[j] * inv % p != 1)
                    inv++;
                for (int k = j; k < 64; k++)
                    x[k] = x[k] * inv % p;
                pivots[j] = x;
                result.Add(v);
                break;
            }
        }
        return result.ToArray();
    }

    // If X of dimension n lies in a space spanned by <=15 rank-one matrices,
    // choose a basis of that space from them. In those coordinates X is a
    // kernel of codimension <=15-n. Each free coordinate gives a basis vector
    // supported on <=16-n coordinates. Thus matrices of rank <=16-n span X.
    // Their degree d=17-n monomial vectors satisfy every d-row minor equation.
    // Project away the known independent pairs. The remaining q coordinates
    // must span all q dimensions, so their degree d monomial vectors must also
    // span >=q dimensions (independent linear forms raised to the dth power).
    // Order pure projected monomials last. In echelon form the number of free
    // coordinates in that suffix bounds the dimension of the projected powers.
    internal static int PowerBound(int[][] x, int known, int p, int degree = 0, int minimum = 0, List<int[]>? directions = null)
    {
        int n = x.Length, d = degree == 0 ? 17 - n : degree;
        if (d < 2 || d > 4 || n > 15 || known >= n || p is not (3 or 5))
            throw new Exception("Unsupported degree");
        var a = x.Select(v => v.ToArray()).ToArray();
        // Sparse row and column bases reduce the cost of determinant expansion.
        foreach (int stride in new[] { 8, 1 })
        {
            int rank = 0;
            for (int h = 0; h < known && rank < 8; h++)
            {
                int step = 8 / stride;
                int pivot = -1, col = -1;
                for (int i = rank; i < 8 && pivot < 0; i++)
                    for (int j = 0; j < 8; j++)
                        if (a[h][i * stride + j * step] != 0)
                        {
                            pivot = i;
                            col = j;
                            break;
                        }
                if (pivot < 0)
                    continue;
                foreach (var v in a)
                    for (int j = 0; j < 8; j++)
                    {
                        int b = pivot * stride + j * step, c = rank * stride + j * step;
                        (v[b], v[c]) = (v[c], v[b]);
                    }
                int inv = 1;
                while (inv * a[h][rank * stride + col * step] % p != 1)
                    inv++;
                for (int i = 0; i < 8; i++)
                    if (i != rank)
                    {
                        int mult = a[h][i * stride + col * step] * inv % p;
                        if (mult == 0)
                            continue;
                        foreach (var v in a)
                            for (int j = 0; j < 8; j++)
                            {
                                int b = i * stride + j * step, c = rank * stride + j * step;
                                v[b] = (v[b] + (p - mult) * v[c]) % p;
                            }
                    }
                rank++;
            }
        }
        var codes = new List<int>();
        void MakeCodes(int bits, int start, int degree)
        {
            if (degree == 0)
            {
                codes.Add(bits);
                return;
            }
            for (int i = start; i < n; i++)
                MakeCodes((bits << 4) + i, i < known ? i + 1 : i, degree - 1);
        }
        // Repeated powers of a known rank-one matrix vanish in all minors:
        // two such columns are proportional, so those coefficients are zero.
        MakeCodes(0, 0, d);
        int size = codes.Count, first = codes.FindIndex(v => (v >> (4 * (d - 1))) >= known);
        var id = Enumerable.Repeat(-1, 1 << (4 * d)).ToArray();
        for (int i = 0; i < size; i++)
        {
            void Permute(int prefix, int remaining, int k)
            {
                if (k == 0)
                {
                    id[prefix] = i;
                    return;
                }
                for (int j = 0; j < k; j++)
                {
                    int low = (1 << (4 * j)) - 1, tail = (remaining & low) | ((remaining >> 4) & ~low);
                    Permute((prefix << 4) + ((remaining >> (j * 4)) & 15), tail, k - 1);
                }
            }
            Permute(0, codes[i], d);
        }
        var cells = Enumerable.Range(0, 64).Select(i => Enumerable.Range(0, n)
            .Where(t => a[t][i] != 0).Select(t => (t, a[t][i])).ToArray()).ToArray();
        var sets = Enumerable.Range(0, 256).Where(m => BitOperations.PopCount((uint)m) == d)
            .Select(m => Enumerable.Range(0, 8).Where(i => (m >> i & 1) != 0).ToArray()).ToArray();
        int width = Vector<ushort>.Count, padded = (size + width - 1) / width * width;
        var pivots = new ushort[size][];
        int[] coeff = new int[size];
        var row = new ushort[padded];
        void Expand(int[] rows, int[] cols, int depth, int used, int code, int scale)
        {
            if (depth == d)
            {
                int at = id[code];
                if (at >= 0)
                    coeff[at] += scale;
                return;
            }
            int sign = 1;
            for (int j = 0; j < d; j++)
                if ((used >> j & 1) == 0)
                {
                    foreach (var (index, z) in cells[8 * rows[depth] + cols[j]])
                        Expand(rows, cols, depth + 1, used | (1 << j), (code << 4) + index, scale * sign * z);
                    sign = -sign;
                }
        }
        int free = size - first;
        foreach (var rows in sets)
            foreach (var cols in sets)
            {
                Array.Clear(coeff);
                Expand(rows, cols, 0, 0, 0, 1);
                for (int i = 0; i < size; i++)
                    row[i] = (ushort)((coeff[i] % p + p) % p);
                for (int i = 0; i < size; i++)
                {
                    int v = row[i] % p;
                    if (v == 0)
                        continue;
                    if (pivots[i] is { } pivot)
                    {
                        // <=1820 updates of at most 16, so ushort suffices.
                        var mult = new Vector<ushort>((ushort)(p - v));
                        for (int j = i / width * width; j < padded; j += width)
                            (new Vector<ushort>(row, j) + mult * new Vector<ushort>(pivot, j)).CopyTo(row, j);
                        continue;
                    }
                    int inv = 1;
                    while (v * inv % p != 1)
                        inv++;
                    var saved = pivots[i] = new ushort[padded];
                    for (int j = i; j < size; j++)
                        saved[j] = (ushort)(row[j] * inv % p);
                    if (i >= first)
                        free--;
                    break;
                }
                if (free == 0)
                    return 0;
            }
        // When linearization alone is inconclusive, check every projective
        // direction of the quotient over the specified field. This last step
        // is field-specific and does not apply to extension fields.
        int qdim = n - known;
        if (free < (minimum > 0 ? minimum : qdim) || qdim > 8)
            return free;
        var admissible = new List<int[]>();
        var powers = new int[size - first];
        var equations = Enumerable.Range(first, size - first).Where(i => pivots[i] != null)
            .Select(i => Enumerable.Range(i, size - i).Where(j => pivots[i][j] != 0)
                .Select(j => (j, pivots[i][j])).ToArray())
            .OrderBy(row => row.Length).ToArray();
        var stamps = new int[size - first];
        int stamp = 0;
        for (int t = 0, scale = 1; t < qdim; t++, scale *= p)
            for (int m = 0; m < scale; m++)
            {
                int[] y = new int[qdim];
                for (int j = 0, c = m; j < t; j++, c /= p)
                    y[j] = c % p;
                y[t] = 1;
                stamp++;
                bool ok = true;
                foreach (var eq in equations)
                {
                    int sum = 0;
                    foreach (var (j, mult) in eq)
                    {
                        if (stamps[j - first] != stamp)
                        {
                            int z = 1, k = codes[j];
                            for (int i = 0; i < d; i++, k >>= 4)
                                z *= y[(k & 15) - known];
                            powers[j - first] = z % p;
                            stamps[j - first] = stamp;
                        }
                        sum += mult * powers[j - first];
                    }
                    if (sum % p != 0)
                    {
                        ok = false;
                        break;
                    }
                }
                if (ok)
                {
                    Array.Resize(ref y, 64);
                    admissible.Add(y);
                }
            }
        directions?.AddRange(admissible);
        int dimension = Independent(admissible, p).Length;
        // For codimension one, if there are no rank-one representatives
        // outside H, the projected code needs q+1 positions. Every pair
        // gives a distinct weight-two word, hence q(q+1)/2 lines.
        if (d == 3 && n == 14 && dimension == qdim && admissible.Count < qdim * (qdim + 1) / 2 &&
            PowerBound(x, known, p, 2) == 0)
            return 0;
        if (d == 4 && n == 13 && dimension == qdim && (qdim + 2 > p + 1 || admissible.Count < qdim * (qdim + 1) * (qdim + 2) / 6))
        {
            // In codimension two, no rank <=2 representative forces
            // minimum distance >=3 and length q+2. Any two parity-check
            // columns must be independent, so q+2 <= p+1. Each triple
            // of columns gives a distinct weight-three projective word.
            int r2 = PowerBound(x, known, p, 3);

            if (r2 == 0)
                return 0;
        }
        return dimension;
    }

    // In codimension two a weight-two word is represented by an actual
    // matrix of rank <=2. For each surviving line in X/H try every lift
    // by H. A rank-two lift has exactly C(p+1,2) unordered decompositions:
    // pick the two column directions, then solve for both row factors.
    internal static bool SplitBound(int[][] x, int known, int p, int need, List<int[]> lines,
        ref int splitChecks)
    {
        if (x.Length != 13 || known != 6 || lines.Count > 64)
            return false;
        var live = new List<int[]>();
        int checks = 0;
        foreach (var line in lines)
        {
            if (Independent(live.Append(line), p).Length == live.Count)
                continue;
            int[] m = new int[64];
            for (int i = known; i < x.Length; i++)
                for (int j = 0; j < 64; j++)
                    m[j] += x[i][j] * line[i - known];
            for (int j = 0; j < 64; j++)
                m[j] %= p;
            if (Visit(0, m))
                live.Add(line);
            if (live.Count >= need)
                break;
        }
        splitChecks += checks;
        return live.Count < need;

        bool Visit(int depth, int[] m)
        {
            if (depth < known)
            {
                for (int s = 0; s < p; s++)
                {
                    if (Visit(depth + 1, m))
                        return true;
                    for (int i = 0; i < 64; i++)
                    {
                        int a = m[i] + x[depth][i];
                        m[i] = a >= p ? a - p : a;
                    }
                }
                return false;
            }
            int k = Array.FindIndex(m, z => z != 0);
            if (k < 0)
                return true;
            int r = k / 8, c = k % 8, t = 0;
            for (; t < 64; t++)
                if (m[t] * m[k] % p != m[8 * (t / 8) + c] * m[8 * r + t % 8] % p)
                    break;
            if (t == 64)
                return true; // Rank one. Leave this line available.
            int u = t / 8, v = t % 8;
            int det = m[k] * m[t] - m[8 * r + v] * m[8 * u + c];
            for (int i = 0; i < 8; i++)
            {
                int a = m[8 * i + c] * m[t] - m[8 * i + v] * m[8 * u + c];
                int b = m[8 * i + v] * m[k] - m[8 * i + c] * m[8 * r + v];
                for (int j = 0; j < 8; j++)
                    if ((det * m[8 * i + j] - a * m[8 * r + j] - b * m[8 * u + j]) % p != 0)
                        return false;
            }
            int[][] cols = Enumerable.Range(0, p + 1).Select(h => Enumerable.Range(0, 8)
                .Select(i => h == p ? m[8 * i + v] : (m[8 * i + c] + h * m[8 * i + v]) % p).ToArray()).ToArray();
            for (int s = 0; s < p; s++)
                for (int h = s + 1; h <= p; h++)
                {
                    var a = cols[s];
                    var b = cols[h];
                    int d = ((a[r] * b[u] - a[u] * b[r]) % p + p) % p, inv = 1;
                    if (d == 0)
                        throw new InvalidDataException("Dependent split");
                    while (d * inv % p != 1)
                        inv++;
                    int[] one = new int[64], two = new int[64];
                    for (int j = 0; j < 8; j++)
                    {
                        int z = ((m[8 * r + j] * b[u] - m[8 * u + j] * b[r]) * inv % p + p) % p;
                        for (int i = 0; i < 8; i++)
                        {
                            int at = 8 * i + j;
                            one[at] = z * a[i] % p;
                            two[at] = (m[at] + p - one[at]) % p;
                        }
                    }
                    var larger = Independent(x.Take(known).Append(one).Append(two).Concat(x.Skip(known)), p);
                    if (larger.Length != 14)
                        return true;
                    checks++;
                    if (PowerBound(larger, 8, p) >= 6)
                        return true;
                }
            return false;
        }
    }
}
