using System.Numerics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        public long ShadowSamples { get; set; }
        public long ShadowShears { get; set; }
        public long ShadowSplits { get; set; }
        public long ShadowResumes { get; set; }
        public Queue<int[]> ShadowParents { get; set; } = [];
        public long ShadowDrops { get; set; }
        public long ShadowRecovered { get; set; }
        public long ShadowRejected { get; set; }
        public long ShadowHits { get; set; }
        public double ShadowMs { get; set; }

        // Work directly in the prime field, with each input coordinate
        // divided by its grid denominator. A modular null vector is only
        // a proposal. Reconstruct the entire sum and certify it over Q.
        internal const int ShadowPrime = 2147483647;
        internal static int Residue(long x)
        {
            long r = x % ShadowPrime;
            return (int)(r < 0 ? r + ShadowPrime : r);
        }

        internal static int Invert(int x)
        {
            if (x == 0)
                throw new DivideByZeroException();
            int result = 1;
            for (int e = ShadowPrime - 2; e != 0; e >>= 1)
            {
                if ((e & 1) != 0)
                    result = Residue((long)result * x);
                x = Residue((long)x * x);
            }
            return result;
        }

        internal static int[] ProjectShadow(int[] f, int den)
        {
            long inv = Invert(den);
            return Array.ConvertAll(f, x => Residue(x * inv));
        }

        internal static IEnumerable<int[]> ShadowCharts(int[] f, bool frame)
        {
            if (!HasProducts(f))
                yield break;
            for (int pass = 0; pass < (frame ? 2 : 1); pass++)
            {
                if (pass == 1)
                {
                    var basis = PrimeFrame(Array.ConvertAll(f, x => (BigInteger)x), ShadowPrime, ShadowPrime);
                    f = Array.ConvertAll(basis, x => (int)x);
                }
                yield return f;
                for (int carrier = 0; carrier < 3; carrier++)
                {
                    var g = (int[])f.Clone();
                    for (int t = 0; t < f.Length; t += Width)
                        for (int axis = 0; axis < 3; axis++)
                        {
                            if (axis == carrier)
                                continue;
                            int a = t + 16 * axis, c = t + 16 * carrier;
                            int pivot = f[a + f.AsSpan(a, 16).IndexOfAnyExcept(0)];
                            long inverse = Invert(pivot);
                            for (int j = 0; j < 16; j++)
                            {
                                g[a + j] = Residue(f[a + j] * inverse);
                                g[c + j] = Residue((long)g[c + j] * pivot);
                            }
                        }
                    yield return g;
                }
            }
        }

        private static (int N, int D) ShadowFraction(int value)
        {
            // 2 * 32767^2 < p gives unique bounded fractions.
            long a = ShadowPrime, b = value, d = 0, e = 1;
            while (b > 32767)
            {
                long q = a / b;
                (a, b) = (b, a - q * b);
                (d, e) = (e, d - q * e);
            }
            return Math.Abs(e) > 32767 ? default : ((int)b * Math.Sign(e), (int)Math.Abs(e));
        }

        internal static int[]? ShadowGrid(int[] f)
        {
            var scaled = new int[f.Length];
            for (int i = 0; i < f.Length; i++)
            {
                var (n, d) = ShadowFraction(f[i]);
                if (d == 0 || Scale % d != 0)
                    return null;
                long v = (long)n * (Scale / d);
                if (v is <= int.MinValue or > int.MaxValue)
                    return null;
                scaled[i] = (int)v;
            }
            return HasProducts(scaled) && Exact(scaled) ? scaled : null;
        }

        internal static int[]? RecoverShadow(int[] f, bool frame = true) =>
            ShadowCharts(f, frame).Select(ShadowGrid).FirstOrDefault(x => x != null);

        // Larger parents still use the packed grid. A discovery may lie
        // outside it, in which case publish the exact rational proof directly.
        internal readonly Queue<string> ShadowProofs = new();

        internal static string? ShadowCertificate(int[] f)
        {
            foreach (var chart in ShadowCharts(f, true))
            {
                var fractions = Array.ConvertAll(chart, ShadowFraction);
                if (fractions.Any(x => x.D == 0))
                    continue;
                var json = LiveReconstruction.RationalCertificate(fractions, "prime shadow walk");
                if (json != null)
                    return json;
            }
            return null;
        }

        // Change two products sharing a projective factor. If u = r*x,
        // add t*r*v to y and subtract t*z from w. The walk can leave
        // both the signed-byte range and the dyadic grid.
        internal static bool ShadowShear(int[] f, Random random, bool cancel = false)
        {
            int n = f.Length / Width;
            int start = random.Next(n), axis = random.Next(3);
            for (int k = 0; k < 3; k++)
                for (int q = 0; q < n; q++)
                {
                    int a = 16 * ((axis + k) % 3), b = (a + 16) % Width, c = 48 - a - b;
                    int i = (start + q) % n * Width;
                    int h = f.AsSpan(i + a, 16).IndexOfAnyExcept(0);
                    if (h < 0)
                        continue;
                    long x = f[i + a + h];
                    for (int j = 0; j < f.Length; j += Width)
                    {
                        long u = f[j + a + h];
                        if (i == j || u == 0)
                            continue;
                        int l = 0;
                        for (; l < 16; l++)
                            if (Residue(x * f[j + a + l] - u * f[i + a + l]) != 0)
                                break;
                        if (l != 16)
                            continue;
                        long t = (random.Next(2) == 0 ? -1L : 1L) * (random.Next(3) == 0 ? Invert(random.Next(2, 8)) : 1);
                        if (cancel)
                        {
                            // Pick a scalar cancelling one coordinate on either
                            // changed leg. This also allows an exact inverse move.
                            int choices = 0;
                            for (int h0 = 0; h0 < 16; h0++)
                            {
                                if (f[i + c + h0] != 0 && f[j + c + h0] != 0 && random.Next(++choices) == 0)
                                    t = Residue((long)f[j + c + h0] * Invert(f[i + c + h0]));
                                if (f[i + b + h0] != 0 && f[j + b + h0] != 0 && random.Next(++choices) == 0)
                                    t = Residue((long)Residue(-x * f[i + b + h0]) * Invert(Residue(u * f[j + b + h0])));
                            }
                        }
                        long tr = Residue(Residue(t * u) * (long)Invert((int)x));
                        for (l = 0; l < 16; l++)
                        {
                            f[i + b + l] = Residue(f[i + b + l] + tr * f[j + b + l]);
                            f[j + c + l] = Residue(f[j + c + l] - t * f[i + c + l]);
                        }
                        return true;
                    }
                }
            return false;
        }

        // Reopen isolated sums using the same two-to-three identity as
        // the device, with non-dyadic scalars in the shadow field.
        internal static int[] ShadowSplit(int[] f, Random random)
        {
            int n = f.Length / Width;
            int i = random.Next(n), j = (i + random.Next(1, n)) % n;
            i *= Width;
            j *= Width;
            int a = 16 * random.Next(3), b = (a + 16) % Width, c = 48 - a - b;
            long t = Invert(3), q = Invert(5);
            int[] g = [.. f, .. f.AsSpan(i, Width)];
            for (int h = 0; h < 16; h++)
            {
                g[i + a + h] = Residue(f[i + a + h] + t * f[j + a + h]);
                g[j + b + h] = Residue(f[j + b + h] - q * f[i + b + h]);
                g[f.Length + a + h] = f[j + a + h];
                g[f.Length + c + h] = Residue(q * f[j + c + h] - t * f[i + c + h]);
            }
            return g;
        }

        // A row stores the 256 coordinates followed by the accumulated
        // coefficients. The current column always has coefficient one.
        internal static int[]? ShadowCollapse(int[] f, int axis, int[] buffer)
        {
            int n = f.Length / Width, stride = 256 + n;
            int a = (axis + 1) % 3 * 16, b = (axis + 2) % 3 * 16;
            Span<int> pivots = stackalloc int[64];
            for (int i = 0; i < n; i++)
            {
                var row = buffer.AsSpan(i * stride, stride);
                row[256..].Clear();
                row[256 + i] = 1;
                for (int h = 0; h < 256; h++)
                    row[h] = Residue((long)f[i * Width + a + h / 16] * f[i * Width + b + h % 16]);
                for (int j = 0; j < i; j++)
                {
                    long factor = row[pivots[j]];
                    if (factor == 0)
                        continue;
                    var prior = buffer.AsSpan(j * stride, stride);
                    for (int h = pivots[j]; h < stride; h++)
                        row[h] = Residue(row[h] - factor * prior[h]);
                }
                int pivot = row[..256].IndexOfAnyExcept(0);
                if (pivot >= 0)
                {
                    long inverse = Invert(row[pivot]);
                    pivots[i] = pivot;
                    for (int h = pivot; h < stride; h++)
                        row[h] = Residue(row[h] * inverse);
                    continue;
                }

                var g = (int[])f.Clone();
                for (int j = 0; j < i; j++)
                    for (int h = axis * 16; h < axis * 16 + 16; h++)
                        g[j * Width + h] = Residue(f[j * Width + h] - (long)row[256 + j] * f[i * Width + h]);
                Array.Clear(g, i * Width, Width);
                return g.Chunk(Width).Where(HasProducts).SelectMany(t => t).ToArray();
            }
            return null;
        }

        private void ProbeShadow(int[] sample, int denominator, Random random)
        {
            long tick = System.Diagnostics.Stopwatch.GetTimestamp();
            ShadowSamples++;
            var f = ProjectShadow(sample, denominator);
            int[] buffer = System.Buffers.ArrayPool<int>.Shared.Rent(64 * 320);
            try
            {
                ShadowWalk(f, random, buffer, ShadowSamples % 16 == 1 ? 64 : 8);
            }
            finally
            {
                System.Buffers.ArrayPool<int>.Shared.Return(buffer);
                ShadowMs += System.Diagnostics.Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            }
        }

        private void HarvestShadow(int[] f)
        {
            bool discovery = f.Length >= 2 * Width && f.Length <= 47 * Width;
            if (f.Length < 2 * Width || RecoverShadow(f, frame: discovery) is not { } result)
            {
                if (discovery && ShadowCertificate(f) is { } proof)
                {
                    ShadowProofs.Enqueue(proof);
                    Minimum = Math.Min(Minimum, f.Length / Width);
                    ShadowRecovered++;
                    ShadowHits++;
                    return;
                }
                ShadowRejected++;
                return;
            }
            ShadowRecovered++;
            if (result.Length > 47 * Width)
            {
                if (result.Length <= 54 * Width && !ShadowParents.Any(x => x.AsSpan().SequenceEqual(result)))
                {
                    if (ShadowParents.Count >= 8)
                        ShadowParents.Dequeue();
                    ShadowParents.Enqueue(result);
                }
                return;
            }
            string key = string.Concat(result.Chunk(Width)
                .Select(t => Convert.ToBase64String(MemoryMarshal.AsBytes(t.AsSpan()))).Order(StringComparer.Ordinal));
            if (!Hits.Add($"0/{Scale}/{key}"))
                return;
            Minimum = Math.Min(Minimum, result.Length / Width);
            ShadowHits++;
            Pending.Enqueue(new Hit(0, Scale, result));
        }
    }
}
