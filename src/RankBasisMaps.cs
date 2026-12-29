using System.Numerics;

internal static partial class RankGpu
{
    // A projective frame in dimension four consists of a basis and a fifth
    // line with four nonzero coordinates in that basis. It determines a map
    // up to one scalar. Bounds on the frame search only affect recall.
    private sealed record BasisMap(int Orientation, long[][] Matrices, int[] Terms);
    private static class Projective
    {
        private static long Primitive(long[] x)
        {
            long g = 0;
            foreach (long v in x)
            {
                long a = Math.Abs(v);
                while (a != 0)
                    (g, a) = (a, g % a);
            }
            if (g == 0)
                return 0;
            g *= Math.Sign(x.First(v => v != 0));
            for (int i = 0; i < x.Length; i++)
                x[i] /= g;
            return g;
        }
        private static long[] Multiply(long[] a, long[] b)
        {
            int cols = b.Length / 4;
            long[] c = new long[b.Length];
            checked
            {
                for (int i = 0; i < 4; i++)
                    for (int k = 0; k < 4; k++)
                        for (int j = 0; j < cols; j++)
                            c[i * cols + j] += a[4 * i + k] * b[k * cols + j];
            }
            return c;
        }
        private static long[] Adj(long[] m)
        {
            long[] adj = new long[16];
            Span<long> s = stackalloc long[9];
            checked
            {
                for (int i = 0; i < 16; i++)
                {
                    int pos = 0;
                    for (int j = 0; j < 16; j++)
                        if (j % 4 != i / 4 && j / 4 != i % 4)
                            s[pos++] = m[j];
                    long v = s[0] * (s[4] * s[8] - s[5] * s[7]) - s[1] * (s[3] * s[8] - s[5] * s[6]) + s[2] * (s[3] * s[7] - s[4] * s[6]);
                    adj[i] = (i / 4 + i % 4) % 2 == 0 ? v : -v;
                }
            }
            return adj;
        }
        private static long Det(long[] m, long[] adj) => checked(m[0] * adj[0] + m[1] * adj[4] + m[2] * adj[8] + m[3] * adj[12]);
        private static long[][] Axis(int[] f, int axis, int orientation)
        {
            int src = (orientation + (orientation < 3 ? axis : 3 - axis)) % 3;
            long[][] a = new long[f.Length / Width][];
            for (int i = 0; i < a.Length; i++)
            {
                a[i] = new long[16];
                for (int j = 0; j < 16; j++)
                    a[i][j] = f[i * Width + src * 16 + (orientation < 3 ? j : 4 * (j % 4) + j / 4)];
            }
            return a;
        }
        private static List<long[]> Lines(long[][] matrices)
        {
            List<long[]> lines = [];
            foreach (var m in matrices)
            {
                int pivot = Array.FindIndex(m, x => x != 0);
                if (pivot < 0)
                    continue;
                int c = pivot % 4, r = pivot - c;
                bool good = true;
                for (int i = 0; i < 16; i++)
                    if (m[i] * m[pivot] != m[r + i % 4] * m[4 * (i / 4) + c])
                    {
                        good = false;
                        break;
                    }
                if (!good)
                    continue;
                long[] v = [m[c], m[4 + c], m[8 + c], m[12 + c]];
                Primitive(v);
                if (!lines.Any(w => w.AsSpan().SequenceEqual(v)))
                    lines.Add(v);
            }
            return lines;
        }
        // Enumerate frames containing the distinguished defect line first.
        private static IEnumerable<long[]> Frames(List<long[]> lines)
        {
            if (lines.Count is < 5 or > 12)
                yield break;
            var ix = new int[5];
            foreach (var frame in Visit(1, 1))
                yield return frame;
            IEnumerable<long[]> Visit(int depth, int mask)
            {
                if (depth < 5)
                {
                    for (int i = 1; i < lines.Count; i++)
                    {
                        if ((mask & (1 << i)) != 0)
                            continue;
                        ix[depth] = i;
                        foreach (var next in Visit(depth + 1, mask | (1 << i)))
                            yield return next;
                    }
                    yield break;
                }
                long[] m = new long[16];
                for (int i = 0; i < 16; i++)
                    m[i] = lines[ix[i % 4]][i / 4];
                var adj = Adj(m);
                if (Det(m, adj) == 0)
                    yield break;
                long[] coord = Multiply(adj, lines[ix[4]]);
                if (coord.Contains(0L))
                    yield break;
                for (int i = 0; i < 16; i++)
                    m[i] = checked(m[i] * coord[i % 4]);
                Primitive(m);
                yield return m;
            }
        }
        private static List<long[]> Maps(long[][] src, long[][] dst)
        {
            List<long[]> result = [];
            var x = Lines(src);
            var y = Lines(dst);
            if (x.Count != y.Count)
                return result;
            var basis = Frames(x).FirstOrDefault();
            if (basis == null)
                return result;
            var inv = Adj(basis);
            Primitive(inv);
            foreach (var target in Frames(y))
            {
                var g = Multiply(target, inv);
                Primitive(g);
                bool match = true;
                foreach (var line in x)
                {
                    var mapped = Multiply(g, line);
                    Primitive(mapped);
                    if (!y.Any(z => z.AsSpan().SequenceEqual(mapped)))
                    {
                        match = false;
                        break;
                    }
                }
                if (match)
                    result.Add(g);
                if (result.Count >= 64)
                    break;
            }
            return result;
        }
        private static string Direction(long[] m)
        {
            var v = (long[])m.Clone();
            Primitive(v);
            return string.Join(',', v);
        }
        private static List<(int Left, int Right)> Edges(long[][] src, long[][] dst, List<long[]> left, List<long[]> right)
        {
            var allowed = dst.Select(Direction).ToHashSet();
            string defect = Direction(dst[0]);
            List<(int, int)> result = [];
            var inverse = right.Select(Adj).ToArray();
            for (int i = 0; i < left.Count; i++)
                for (int j = 0; j < right.Count; j++)
                {
                    bool ok = true;
                    for (int k = 0; k < src.Length; k++)
                    {
                        var m = Multiply(Multiply(left[i], src[k]), inverse[j]);
                        string dir = Direction(m);
                        if (k == 0 ? dir != defect : !allowed.Contains(dir))
                        {
                            ok = false;
                            break;
                        }
                    }
                    if (ok)
                        result.Add((i, j));
                }
            return result;
        }

        // Compare the full product multiset, including its signed rational
        // weights. The action preserves tr(U V W), so the residual follows.
        private static int[]? Verify(RepairPoint from, RepairPoint to, long[][][] source, long[][] g)
        {
            var adj = g.Select(Adj).ToArray();
            BigInteger det = 1;
            for (int j = 0; j < 3; j++)
                det *= Det(g[j], adj[j]);
            if (det.IsZero)
                return null;
            Dictionary<string, Queue<int>> wanted = [];
            for (int t = 0; t < 47; t++)
            {
                var key = ProductSignature(to.Values, to.D, t * Width)!;
                if (!wanted.TryGetValue(key, out var queue))
                    wanted.Add(key, queue = new());
                queue.Enqueue(t);
            }
            int[] match = new int[47];
            for (int t = 0; t < 47; t++)
            {
                BigInteger weight = BigInteger.Pow(48 / from.D, 3);
                long[] directions = new long[Width];
                for (int j = 0; j < 3; j++)
                {
                    var v = Multiply(Multiply(g[j], source[j][t + 1]), adj[(j + 1) % 3]);
                    weight *= Primitive(v);
                    v.CopyTo(directions, j * 16);
                }
                if (weight % det != 0)
                    return null;
                var key = (weight / det) + "/" + string.Join(',', directions);
                if (!wanted.TryGetValue(key, out var queue) || !queue.TryDequeue(out match[t]))
                    return null;
            }
            return match;
        }
        internal static BasisMap? Find(RepairPoint from, RepairPoint to, bool nontrivial = false)
        {
            if (from.Values.Length != 47 * Width || to.Values.Length != 47 * Width || FamilyKey(from) != FamilyKey(to))
                return null;
            var a = MissingDirections(GridResidual(from.Values, from.D));
            var b = MissingDirections(GridResidual(to.Values, to.D));
            if (a == null || b == null)
                return null;
            int[] f = [.. a, .. from.Values], t = [.. b, .. to.Values];
            int[] axes = [0, 1, 2];
            var dst = axes.Select(l => Axis(t, l, 0)).ToArray();
            for (int perm = 0; perm < 6; perm++)
            {
                try
                {
                    var src = axes.Select(l => Axis(f, l, perm)).ToArray();
                    var options = axes.Select(l => Maps(src[l], dst[l])).ToArray();
                    if (options.Any(v => v.Count == 0))
                        continue;
                    var edges = axes.Select(l => Edges(src[l], dst[l], options[l], options[(l + 1) % 3])).ToArray();
                    foreach (var (i, j) in edges[0])
                        foreach (var (u, k) in edges[1])
                        {
                            if (u != j || !edges[2].Contains((k, i)))
                                continue;
                            long[][] g = [options[0][i], options[1][j], options[2][k]];
                            var terms = Verify(from, to, src, g);
                            if (terms != null && (!nontrivial || terms.Where((x, l) => x != l).Any()))
                                return new(perm, g, terms);
                        }
                }
                catch (OverflowException) { /* An unrepresentable map cannot justify pruning. */ }
            }
            return null;
        }
    }
}
