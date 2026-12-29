using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        private static readonly int[][] Inverses = [InverseTable(3), InverseTable(5), InverseTable(101), InverseTable(7), InverseTable(11), InverseTable(13)];
        private static int[] InverseFor(int p) => Inverses[p switch
        {
            3 => 0,
            5 => 1,
            101 => 2,
            7 => 3,
            11 => 4,
            13 => 5,
            _ => throw new ArgumentOutOfRangeException(nameof(p))
        }];
        internal static int[] InverseTable(int p) =>
            Enumerable.Range(0, p).Select(x => x == 0 ? 0 : Reciprocal(x, p)).ToArray();

        // X[k] = a X[i] + b X[j], with optional quotient by a residual column.
        // For pairs, J = -1. For singletons both I and J are -1.
        internal readonly record struct Relation(int I, int J, int K, int A, int B);

        private static int Reduce(Span<byte> v, ReadOnlySpan<byte> u, int pivot, int p)
        {
            int scale = p - v[pivot];
            if (scale != p)
                for (int j = 0; j < 16; j++)
                    v[j] = (byte)((v[j] + scale * u[j]) % p);
            return v.IndexOfAnyExcept((byte)0);
        }

        private static void Relations(ReadOnlySpan<byte> points, int p, int[] inv, List<Relation> result,
            Dictionary<Vector128<byte>, (int Index, int Scale)> seen)
        {
            result.Clear();
            Span<byte> u = stackalloc byte[16], v = stackalloc byte[16];
            // Group proportional points, then group again modulo each base line.
            for (int i = -1; i < points.Length / 16 && result.Count < 48; i++)
            {
                int pivot = -1;
                if (i >= 0)
                {
                    points.Slice(16 * i, 16).CopyTo(u);
                    pivot = u.IndexOfAnyExcept((byte)0);
                    if (pivot < 0)
                        continue;
                    int m = inv[u[pivot]];
                    for (int q = 0; q < 16; q++)
                        u[q] = (byte)(u[q] * m % p);
                }
                seen.Clear();
                for (int k = i + 1; k < points.Length / 16; k++)
                {
                    points.Slice(16 * k, 16).CopyTo(v);
                    int j = i < 0 ? v.IndexOfAnyExcept((byte)0) : Reduce(v, u, pivot, p);
                    if (j < 0)
                    {
                        if (i < 0)
                            result.Add(new(-1, -1, k, 0, 0));
                        continue;
                    }
                    int scale = v[j], m = inv[scale];
                    for (int q = j; q < 16; q++)
                        v[q] = (byte)(v[q] * m % p);
                    var key = MemoryMarshal.Read<Vector128<byte>>(v);
                    if (seen.TryAdd(key, (k, scale)))
                        continue;
                    var (other, prior) = seen[key];
                    int b = scale * inv[prior] % p;
                    if (i < 0)
                        result.Add(new(other, -1, k, b, 0));
                    else
                    {
                        int a = (points[16 * k + pivot] + (p - b) * points[16 * other + pivot]) *
                            inv[points[16 * i + pivot]] % p;
                        if (a != 0)
                            result.Add(new(i, other, k, a, b));
                    }
                }
            }
        }

        internal static void Rewrites(Population s, Entry source, Random rng, List<Entry> output, int limit)
        {
            int p = s.P, start = rng.Next(3);
            int[] inv = InverseFor(p);
            Span<byte> points = stackalloc byte[16 * s.Rank];
            Span<byte> column = stackalloc byte[16], slice = stackalloc byte[256];
            var relations = new List<Relation>();
            var seen = new Dictionary<Vector128<byte>, (int, int)>(s.Rank);
            int trials = 0;
            for (int turn = 0; turn < 3 && output.Count < limit; turn++)
            {
                int axis = (start + turn) % 3, offset = 16 * axis;
                for (int i = 0; i < s.Rank; i++)
                    source.Factors.AsSpan(Width * i + offset, 16).CopyTo(points[(16 * i)..]);
                Relations(points, p, inv, relations, seen);
                foreach (var r in relations)
                {
                    if (output.Count >= limit || output.Count >= 8 * (turn + 1))
                        break;
                    if (Box(source.Factors, r, axis, p, inv, rng) is not { } f)
                        continue;
                    output.Add(source with { Factors = f, Defects = [] });
                    s.BoxMoves++;
                    if (r.J >= 0)
                        s.TripleBoxes++;
                }
                if (source.Support.Length == 0 || trials >= 6 || output.Count >= limit)
                    continue;

                // Split off one column times one slice of the residual. For a
                // rank-one flattening this accounts for the entire residual.
                int packed = source.Support[rng.Next(source.Support.Length)];
                int pivot = (packed >> (16 - 4 * axis)) & 15;
                int address = (packed >> 8) & ~(15 << (8 - 4 * axis));
                int normal = inv[packed & 255];
                column.Clear();
                slice.Clear();
                foreach (int item in source.Support)
                {
                    int id = item >> 8, value = item & 255;
                    int row = (id >> (8 - 4 * axis)) & 15;
                    if ((id & ~(15 << (8 - 4 * axis))) == address)
                        column[row] = (byte)(value * normal % p);
                    if (row == pivot)
                        slice[axis == 0 ? id & 255 : axis == 1 ? (id & 15) * 16 + (id >> 8) : id >> 4] = (byte)value;
                }
                for (int i = 0; i < s.Rank; i++)
                    Reduce(points.Slice(16 * i, 16), column, pivot, p);
                Relations(points, p, inv, relations, seen);
                rng.Shuffle(CollectionsMarshal.AsSpan(relations));
                foreach (var r in relations)
                {
                    if (trials >= 6 || output.Count >= limit)
                        break;
                    trials++;
                    s.CircuitTrials++;
                    var f = Circuit(source.Factors, r, axis, column, slice, pivot, p, inv, rng, out bool exact);
                    if (f == null)
                        continue;
                    // The old support is stale after absorbing the slice.
                    output.Add(new(f, 0, [], [], []));
                    if (exact)
                        s.CircuitClosures++;
                    else
                        s.CircuitProjections++;
                }
            }
        }

        private static bool Subtract(Span<byte> dst, ReadOnlySpan<byte> src, int scale, int p)
        {
            for (int q = 0; q < 16; q++)
                dst[q] = (byte)((dst[q] + (p - scale) * src[q]) % p);
            return dst.ContainsAnyExcept((byte)0);
        }

        // Given Bk = scale Bi, send Ci to Ci+t Ck and Ak to Ak-(t/scale) Ai.
        // Callers discard or restore the proposal when a resulting leg vanishes.
        private static bool Shear(Span<byte> f, int i, int k, int axis, int inverseScale, int p, int t)
        {
            int a = 16 * ((axis + 2) % 3), c = 16 * ((axis + 1) % 3);
            return Subtract(f.Slice(i + c, 16), f.Slice(k + c, 16), p - t, p) &&
                Subtract(f.Slice(k + a, 16), f.Slice(i + a, 16), t * inverseScale % p, p);
        }

        private static byte[]? Box(byte[] x, Relation r, int axis, int p, int[] inv, Random rng)
        {
            int a = 16 * ((axis + 2) % 3), b = 16 * axis, c = 16 * ((axis + 1) % 3);
            int i = Width * r.I, j = Width * r.J, k = Width * r.K;
            if (r.J < 0)
            {
                var f = (byte[])x.Clone();
                return Shear(f, i, k, axis, inv[r.A], p, rng.Next(1, p)) ? f : null;
            }

            // Bk = a Bi + b Bj. Solve Ck = u Ci + v Cj in the other leg.
            var ci = x.AsSpan(i + c, 16);
            var cj = x.AsSpan(j + c, 16);
            var ck = x.AsSpan(k + c, 16);
            int h = ci.IndexOfAnyExcept((byte)0), l = 0;
            while (l < 16 && (ci[h] * cj[l] - ci[l] * cj[h]) % p == 0)
                l++;
            if (l == 16)
                return null;
            int d = inv[Mod(ci[h] * cj[l] - ci[l] * cj[h], p)];
            int u = Mod((ck[h] * cj[l] - ck[l] * cj[h]) * d, p);
            int v = Mod((ci[h] * ck[l] - ci[l] * ck[h]) * d, p);
            if (u == 0 || v == 0)
                return null;
            for (int q = 0; q < 16; q++)
                if ((u * ci[q] + v * cj[q]) % p != ck[q])
                    return null;

            // Mi + z Mj + y Mk factors as (Bi + w Bj)(m Ci + n Cj).
            int y = rng.Next(1, p);
            if ((1 + y * r.A * u) % p == 0)
                y = p - y;
            int m = (1 + y * r.A * u) % p, n = y * r.A * v % p;
            int w = y * r.B * u * inv[m] % p, z = Mod(w * n - y * r.B * v, p);
            var result = (byte[])x.Clone();
            if (!Subtract(result.AsSpan(j + a, 16), x.AsSpan(i + a, 16), z, p) ||
                !Subtract(result.AsSpan(k + a, 16), x.AsSpan(i + a, 16), y, p))
                return null;
            for (int q = 0; q < 16; q++)
            {
                result[i + b + q] = (byte)((x[i + b + q] + w * x[j + b + q]) % p);
                result[i + c + q] = (byte)((m * ci[q] + n * cj[q]) % p);
            }
            return result;
        }

        // For a circuit Ak = a Ai + b Aj + c U, the removed products plus
        // U x R have pair matrices Mi+a Mk, Mj+b Mk and R+c Mk in basis
        // (Ai, Aj, U). Omit absent columns for singleton and pair circuits.
        internal static byte[]? Circuit(byte[] x, Relation r, int axis, ReadOnlySpan<byte> column,
            ReadOnlySpan<byte> slice, int pivot, int p, int[] inv, Random rng, out bool exact)
        {
            exact = false;
            int a = 16 * axis, b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
            int n = r.J >= 0 ? 3 : r.I >= 0 ? 2 : 1;
            Span<int> ids = stackalloc int[3] { Width * r.I, Width * r.J, Width * r.K };
            ids[n - 1] = Width * r.K;
            Span<int> weights = stackalloc int[3] { r.A, r.B, 0 };
            int last = ids[n - 1], scale = x[last + a + pivot];
            for (int i = 0; i < n - 1; i++)
                scale -= weights[i] * x[ids[i] + a + pivot];
            weights[n - 1] = Mod(scale, p);

            Span<int> basis = stackalloc int[3 * 256];
            basis.Clear();
            for (int row = 0; row < n; row++)
            {
                int t = ids[row];
                for (int q = 0; q < 256; q++)
                {
                    int value = row == n - 1 ? slice[q] : x[t + b + q / 16] * x[t + c + q % 16];
                    basis[256 * row + q] = (value + weights[row] * x[last + b + q / 16] * x[last + c + q % 16]) % p;
                }
            }

            // Search projective combinations for independent rank-one lines.
            // The pencil is exhaustive. Sample the affine plane at large p.
            Span<int> transform = stackalloc int[9], vector = stackalloc int[3];
            Span<byte> pairs = stackalloc byte[3 * 32];
            int found = 0;
            int lines = n == 1 ? 1 : n == 2 ? p + 1 : p * p + p + 1;
            int budget = Math.Min(lines, 384);
            for (int trial = 0; trial < budget + n && found < n; trial++)
            {
                vector.Clear();
                bool project = trial >= budget;
                if (trial < n || project)
                    vector[project ? trial - budget : trial] = 1;
                else if (n == 2)
                {
                    vector[0] = 1;
                    vector[1] = trial - 1;
                }
                else if (trial < 3 * p)
                {
                    int axisPair = (trial - 3) / (p - 1);
                    vector[axisPair] = 1;
                    vector[(axisPair + 1) % 3] = (trial - 3) % (p - 1) + 1;
                }
                else
                {
                    int k = lines > budget ? rng.Next((p - 1) * (p - 1)) : trial - 3 * p;
                    vector[0] = 1;
                    vector[1] = k / (p - 1) + 1;
                    vector[2] = k % (p - 1) + 1;
                }
                if (!Independent(transform, found, vector, p))
                    continue;
                if (!FactorCombination(basis, vector, p, inv, project, pairs.Slice(32 * found, 32)))
                    continue;
                vector.CopyTo(transform[(3 * found)..]);
                found++;
                if (!project && found == n)
                    exact = true;
            }
            if (found < n)
                return null;

            // Row-reduce the chosen directions to obtain the inverse map on
            // the free legs. Approximate lines use the same change of basis.
            Span<int> inverse = stackalloc int[9];
            inverse.Clear();
            for (int i = 0; i < n; i++)
                inverse[4 * i] = 1;
            for (int i = 0; i < n; i++)
            {
                int t = i;
                while (transform[3 * t + i] == 0)
                    t++;
                for (int j = 0; j < n; j++)
                {
                    int h = 3 * i + j, k = 3 * t + j;
                    (transform[h], transform[k]) = (transform[k], transform[h]);
                    (inverse[h], inverse[k]) = (inverse[k], inverse[h]);
                }
                int m = inv[transform[4 * i]];
                for (int j = 0; j < n; j++)
                {
                    transform[3 * i + j] = transform[3 * i + j] * m % p;
                    inverse[3 * i + j] = inverse[3 * i + j] * m % p;
                }
                for (int j = 0; j < n; j++)
                {
                    if (i == j)
                        continue;
                    int h = p - transform[3 * j + i];
                    for (int q = 0; q < n; q++)
                    {
                        transform[3 * j + q] = (transform[3 * j + q] + h * transform[3 * i + q]) % p;
                        inverse[3 * j + q] = (inverse[3 * j + q] + h * inverse[3 * i + q]) % p;
                    }
                }
            }
            var f = (byte[])x.Clone();
            for (int i = 0; i < n; i++)
            {
                int t = ids[i];
                pairs.Slice(32 * i, 16).CopyTo(f.AsSpan(t + b));
                pairs.Slice(32 * i + 16, 16).CopyTo(f.AsSpan(t + c));
                for (int j = 0; j < 16; j++)
                {
                    int v = column[j] * inverse[3 * (n - 1) + i];
                    for (int q = 0; q < n - 1; q++)
                        v += x[ids[q] + a + j] * inverse[3 * q + i];
                    f[t + a + j] = (byte)(v % p);
                }
                if (!f.AsSpan(t + a, 16).ContainsAnyExcept((byte)0))
                    return null;
            }
            return f.AsSpan().SequenceEqual(x) ? null : f;
        }

        private static bool Independent(ReadOnlySpan<int> rows, int count, ReadOnlySpan<int> v, int p)
        {
            if (count == 0)
                return true;
            int x = rows[1] * v[2] - rows[2] * v[1], y = rows[2] * v[0] - rows[0] * v[2];
            int z = rows[0] * v[1] - rows[1] * v[0];
            return count == 1 ? x % p != 0 || y % p != 0 || z % p != 0 :
                (rows[3] * x + rows[4] * y + rows[5] * z) % p != 0;
        }

        // A nonzero pivot fixes both factors. A projection retains its row
        // and column even if the other entries fail the rank-one test.
        private static bool FactorCombination(ReadOnlySpan<int> m, ReadOnlySpan<int> v, int p, int[] inv,
            bool project, Span<byte> pair)
        {
            int pivot = 0, value = 0;
            for (; pivot < 256; pivot++)
            {
                value = (m[pivot] * v[0] + m[256 + pivot] * v[1] + m[512 + pivot] * v[2]) % p;
                if (value != 0)
                    break;
            }
            if (pivot == 256)
                return false;
            for (int j = 0; j < 16; j++)
            {
                int col = 16 * j + pivot % 16, row = pivot / 16 * 16 + j;
                pair[j] = (byte)((m[col] * v[0] + m[col + 256] * v[1] + m[col + 512] * v[2]) * inv[value] % p);
                pair[16 + j] = (byte)((m[row] * v[0] + m[row + 256] * v[1] + m[row + 512] * v[2]) % p);
            }
            if (!project)
                for (int j = 0; j < 256; j++)
                    if ((m[j] * v[0] + m[j + 256] * v[1] + m[j + 512] * v[2] - pair[j / 16] * pair[16 + j % 16]) % p != 0)
                        return false;
            return true;
        }
    }
}
