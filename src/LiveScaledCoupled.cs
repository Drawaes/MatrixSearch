internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // Affine solutions over Z/(2q). The columns span the homogeneous
        // solutions, including torsion. An inconsistent row changes nothing.
        internal sealed class WindowSystem
        {
            private readonly int mask;
            private readonly int[] point;
            private readonly int[][] columns;
            private int count;

            internal WindowSystem(int width, int q)
            {
                mask = 2 * q - 1;
                count = width;
                point = new int[width];
                columns = new int[width][];
                for (int j = 0; j < width; j++)
                {
                    columns[j] = new int[width];
                    columns[j][j] = 1;
                }
            }

            private static int Dot(ReadOnlySpan<int> row, int[] x)
            {
                int sum = 0;
                for (int i = 0; i < row.Length; i++)
                    sum += row[i] * x[i];
                return sum;
            }

            private void Add(int[] dest, int[] source, int scale)
            {
                for (int i = 0; i < dest.Length; i++)
                    dest[i] = (dest[i] + scale * source[i]) & mask;
            }

            internal bool Constrain(ReadOnlySpan<int> row, int rhs)
            {
                Span<int> values = stackalloc int[count];
                int pivot = -1, divisor = mask + 1;
                for (int j = 0; j < count; j++)
                {
                    int v = values[j] = Dot(row, columns[j]) & mask;
                    if (v != 0 && (v & -v) < divisor)
                    {
                        pivot = j;
                        divisor = v & -v;
                    }
                }
                int need = (rhs - Dot(row, point)) & mask;
                if (need % divisor != 0)
                    return false;
                if (pivot < 0)
                    return true;
                // The pivot divides the row. Solve for its coefficient
                // modulo 2q/divisor and retain multiples of that period.
                int period = (mask + 1) / divisor, odd = values[pivot] / divisor, inv = 1;
                while ((inv * odd) % period != 1)
                    inv += 2;
                var basis = columns[pivot];
                Add(point, basis, need / divisor * inv);
                for (int j = 0; j < count; j++)
                    if (j != pivot && values[j] != 0)
                        Add(columns[j], basis, -values[j] / divisor * inv);
                for (int i = 0; i < basis.Length; i++)
                    basis[i] = basis[i] * period & mask;
                if (!basis.AsSpan().ContainsAnyExcept(0))
                    columns[pivot] = columns[--count];
                return true;
            }

            internal int[] Sample(Random rng)
            {
                var result = point.ToArray();
                for (int j = 0; j < count; j++)
                    Add(result, columns[j], rng.Next(mask + 1));
                return result;
            }
        }

        // Change the coordinate of one leg at an erroneous tensor entry
        // across the whole rank. Preserve all lower digits, then greedily
        // constrain the top digit. The first leg leaves the intersection
        // with the second plane open. The second uses the modified factors.
        private static int[]? FitPlane(int[] x, int[] residual, int q, int h, int axis, int other,
            int[]? first, Random rng, bool strict)
        {
            int rank = x.Length / 48, c = 3 - axis - other;
            int stride = 256 >> (4 * axis), step = 256 >> (4 * other), last = 256 >> (4 * c);
            int i = h / stride % 16, j = h / step % 16, k = h / last % 16;
            var system = new WindowSystem(rank, q);
            Span<int> row = stackalloc int[rank];
            // Multiplication by two embeds a constraint mod q into mod 2q.
            for (int pass = 0; pass < 2; pass++)
            {
                if (pass == 1 && first != null)
                {
                    for (int t = 0; t < rank; t++)
                        row[t] = x[t * 48 + 16 * other + j] * x[t * 48 + 16 * c + k];
                    if (!system.Constrain(row, residual[h]))
                        return null;
                    if (strict)
                    {
                        for (int t = 0; t < rank; t++)
                            row[t] = first[t] * x[t * 48 + 16 * c + k];
                        if (!system.Constrain(row, q))
                            return null;
                    }
                }
                int start = rng.Next(256);
                for (int index = 0; index < 256; index++)
                {
                    int pair = (index + start) & 255, u = pair / 16, v = pair % 16;
                    // Leave some freedom for the mixed term. The refit
                    // below revisits these omitted top-digit constraints.
                    if (first == null)
                    {
                        if (u == j && (!strict || pass == 1))
                            continue;
                        if (pass == 1 && rng.Next(3) == 0)
                            continue;
                    }
                    int at = stride * i + step * u + last * v;
                    int scale = pass == 0 ? 2 : 1;
                    bool active = false;
                    for (int t = 0; t < rank; t++)
                    {
                        int value = scale * x[t * 48 + 16 * other + u] * x[t * 48 + 16 * c + v] & (2 * q - 1);
                        row[t] = value;
                        active |= value != 0;
                    }
                    if (!active && residual[at] == 0)
                        continue;
                    if (!system.Constrain(row, scale * residual[at]) && pass == 0)
                        return null; // The second leg need not be able to close the intersection.
                }
            }
            return system.Sample(rng);
        }

        // Count actual tensor changes rather than edits of the factor gauge.
        private static bool WideEnough(int[] x, int[] y, int q, int minimum = 8)
        {
            int changed = 0;
            for (int t = 0; t < x.Length; t += 48)
            {
                if (x.AsSpan(t, 48).SequenceEqual(y.AsSpan(t, 48)))
                    continue;
                bool different = false;
                for (int i = t; i < t + 16 && !different; i++)
                    for (int j = t + 16; j < t + 32 && !different; j++)
                    {
                        int a = x[i] * x[j], b = y[i] * y[j];
                        if ((a | b) == 0)
                            continue;
                        for (int k = t + 32; k < t + 48; k++)
                            if (((a * x[k] - b * y[k]) & (2 * q - 1)) != 0)
                            {
                                different = true;
                                break;
                            }
                    }
                if (different && ++changed == minimum)
                    return true;
            }
            return false;
        }

        private static int[] ApplyPlane(int[] x, int q, int axis, int index, int[] delta)
        {
            var child = x.ToArray();
            for (int t = 0; t < delta.Length; t++)
            {
                int p = 48 * t + 16 * axis + index;
                child[p] = ((x[p] + delta[t] + q) & (2 * q - 1)) - q;
            }
            return child;
        }

        internal static int[]? Coupled(int[] x, int q, int[] residual, int h, int a, int b, Random rng,
            bool strict = false, int target = 0)
        {
            if (target == 0)
                target = q;
            int i = h >> (8 - 4 * a) & 15, j = h >> (8 - 4 * b) & 15;
            var u = FitPlane(x, residual, q, h, a, b, null, rng, strict);
            if (u == null)
                return null;
            var child = ApplyPlane(x, q, a, i, u);
            var v = FitPlane(child, Residual(child, target, 2 * q), q, h, b, a, u, rng, strict);
            if (v == null)
                return null;
            var fixedB = ApplyPlane(x, q, b, j, v);
            int[]? best = null;
            int score = 4097;
            void Consider(int[] delta)
            {
                var y = ApplyPlane(fixedB, q, a, i, delta);
                if (!HasProducts(y))
                    return;
                var check = Residual(y, target, 2 * q);
                if (check[h] != 0 || check.Any(r => r % q != 0))
                    throw new InvalidDataException("Invalid coupled repair");
                int errors = check.Count(r => r != 0);
                // The width is an exploration policy. Always keep a
                // modular zero, including on parents without a width bound.
                if (errors < score && (errors == 0 || WideEnough(x, y, q)))
                {
                    best = y;
                    score = errors;
                }
            }
            Consider(u);
            // Refit the first plane with the second now fixed. The second
            // edit alone need not preserve q, so fit its actual residual.
            if (score != 0 && FitPlane(fixedB, Residual(fixedB, target, 2 * q), q, h, a, b, v, rng, strict) is { } refined)
                Consider(refined);
            return best;
        }

        internal static int[]? CoupledTemplate(Lane lane, int q, Random rng, Batch? batch = null)
        {
            var eligible = lane.Deleted.Where(e => e.Modulus == q).ToArray();
            if (eligible.Length == 0)
                return null;
            var parent = eligible[lane.CoupledAttempts++ % eligible.Length];
            var x = Array.ConvertAll(parent.Data, b => (int)(sbyte)b);
            var residual = Residual(x, q, 2 * q);
            if (residual.Any(r => r % q != 0) || CountNonzero(residual) != parent.Errors || parent.Errors == 0)
                throw new InvalidDataException("Invalid coupled parent");
            int h = Enumerable.Range(0, residual.Length).Where(i => residual[i] != 0).ElementAt(rng.Next(parent.Errors));
            int[]? best = null;
            int score = 4097, start = rng.Next(6);
            for (int trial = 0; trial < 6; trial++)
            {
                int order = (start + trial) % 6, a = order % 3, b = (a + 1 + order / 3) % 3;
                var child = Coupled(x, q, residual, h, a, b, rng, strict: trial % 2 == 1);
                if (child == null)
                    continue;
                int errors = Inspect(child, q, out _, out _);
                if (errors < score)
                {
                    best = child;
                    score = errors;
                }
                if (score == 0)
                    break;
            }
            if (best == null)
                return null;
            for (int axis = 0; axis < 3 && score > 0; axis++)
            {
                var child = RepairDigit(best, q, axis, rng, -1, frozen: h);
                if (child == null)
                    continue;
                int errors = Inspect(child, q, out _, out int m);
                if (m < q || errors >= score)
                    throw new InvalidDataException("Invalid coupled refinement");
                if (errors != 0 && !WideEnough(x, child, q))
                    continue;
                best = child;
                score = errors;
            }
            if (batch != null)
                batch.ParentScore = parent.Errors;
            lane.CoupledTemplates++;
            if (score < parent.Errors)
                lane.CoupledGains++;
            if (score == 0)
                Enqueue(lane, best, 2 * q, q);
            return best;
        }
    }
}
