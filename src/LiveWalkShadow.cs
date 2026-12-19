using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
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
        private const int ShadowPrime = 2147483647;
        private static int Residue(long x)
        {
            long r = x % ShadowPrime;
            return (int)(r < 0 ? r + ShadowPrime : r);
        }

        private static int Invert(int x)
        {
            if (x == 0) throw new DivideByZeroException();
            int result = 1;
            for (int e = ShadowPrime - 2; e != 0; e >>= 1)
            {
                if ((e & 1) != 0) result = Residue((long)result * x);
                x = Residue((long)x * x);
            }
            return result;
        }

        private static int[] ProjectShadow(int[] f, int den)
        {
            long inv = Invert(den);
            return Array.ConvertAll(f, x => Residue(x * inv));
        }

        private static int[]? RecoverShadow(int[] f)
        {
            var scaled = new int[f.Length];
            for (int i = 0; i < f.Length; i++)
            {
                // 2 * 32767^2 < p gives unique bounded fractions.
                long a = ShadowPrime, b = f[i], d = 0, e = 1;
                while (b > 32767)
                {
                    long q = a / b;
                    (a, b) = (b, a - q * b);
                    (d, e) = (e, d - q * e);
                }
                if (Math.Abs(e) > 32767 || Scale % e != 0) return null;
                long v = b * (Scale / e);
                if (v is <= int.MinValue or > int.MaxValue) return null;
                scaled[i] = (int)v;
            }
            return HasProducts(scaled) && Exact(scaled) ? scaled : null;
        }

        // Change two products sharing a projective factor. If u = r*x,
        // add t*r*v to y and subtract t*z from w. The walk can leave
        // both the signed-byte range and the dyadic grid.
        private static bool ShadowShear(int[] f, Random random)
        {
            int n = f.Length / Width;
            int start = random.Next(n), axis = random.Next(3);
            for (int k = 0; k < 3; k++)
            for (int q = 0; q < n; q++)
            {
                int a = 16 * ((axis + k) % 3), b = (a + 16) % Width, c = 48 - a - b;
                int i = (start + q) % n * Width;
                int h = f.AsSpan(i + a, 16).IndexOfAnyExcept(0);
                if (h < 0) continue;
                long x = f[i + a + h];
                for (int j = 0; j < f.Length; j += Width)
                {
                    long u = f[j + a + h];
                    if (i == j || u == 0) continue;
                    int l = 0;
                    for (; l < 16; l++)
                        if (Residue(x * f[j + a + l] - u * f[i + a + l]) != 0) break;
                    if (l != 16) continue;
                    long t = (random.Next(2) == 0 ? -1L : 1L) * Invert(random.Next(2, 8));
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
        private static int[] ShadowSplit(int[] f, Random random)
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
        private static int[]? ShadowCollapse(int[] f, int axis, int[] buffer)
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
                    if (factor == 0) continue;
                    var prior = buffer.AsSpan(j * stride, stride);
                    for (int h = pivots[j]; h < stride; h++)
                        row[h] = Residue(row[h] - factor * prior[h]);
                }
                int pivot = row[..256].IndexOfAnyExcept(0);
                if (pivot >= 0)
                {
                    long inverse = Invert(row[pivot]);
                    pivots[i] = pivot;
                    for (int h = pivot; h < stride; h++) row[h] = Residue(row[h] * inverse);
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
                int changes = 0;
                for (int step = 0; step < 8 && f.Length >= 47 * Width; step++)
                {
                    int axis = random.Next(3);
                    int[]? g = null;
                    for (int h = 0; h < 3 && g == null; h++)
                        g = ShadowCollapse(f, (axis + h) % 3, buffer);
                    if (g != null)
                    {
                        ShadowDrops += (f.Length - g.Length) / Width;
                        f = g;
                    }
                    else if (step < 4 && ShadowShear(f, random)) ShadowShears++;
                    else if (step == 0 && f.Length < 64 * Width)
                    {
                        f = ShadowSplit(f, random);
                        ShadowSplits++;
                    }
                    else break;
                    changes++;
                    if (!HasProducts(f)) f = f.Chunk(Width).Where(HasProducts).SelectMany(t => t).ToArray();
                    if (f.Length <= 47 * Width || step == 0) HarvestShadow(f);
                }
                if (changes > 1 && f.Length > 47 * Width) HarvestShadow(f);
            }
            finally
            {
                System.Buffers.ArrayPool<int>.Shared.Return(buffer);
                ShadowMs += System.Diagnostics.Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            }
        }

        private void HarvestShadow(int[] f)
        {
            if (f.Length < 2 * Width || RecoverShadow(f) is not { } result)
            {
                ShadowRejected++;
                return;
            }
            ShadowRecovered++;
            if (result.Length > 47 * Width)
            {
                if (result.Length <= 54 * Width && !ShadowParents.Any(x => x.AsSpan().SequenceEqual(result)))
                {
                    if (ShadowParents.Count >= 8) ShadowParents.Dequeue();
                    ShadowParents.Enqueue(result);
                }
                return;
            }
            string key = string.Concat(result.Chunk(Width)
                .Select(t => Convert.ToBase64String(MemoryMarshal.AsBytes(t.AsSpan()))).Order(StringComparer.Ordinal));
            if (!Hits.Add($"0/{Scale}/{key}")) return;
            Minimum = Math.Min(Minimum, result.Length / Width);
            ShadowHits++;
            Pending.Enqueue(new Hit(0, Scale, result));
        }
    }
}
