using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

// Householder variable projection and L-BFGS adapted from tools/Discovery/Complex.
// Each term stores A_ij, B_jk, C_ki in three row-major blocks of 16.
internal static class LiveQR
{
    // A zero step budget still solves for C. The returned error excludes the ridge penalty.
    internal static (double[] Real, double[] Imaginary, double Relative) Refine(
        double[] real, double[]? imaginary, int steps, double ridge)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(steps);
        return new Session(real, imaginary, ridge).Advance(steps);
    }

    // Keep one session per uninterrupted trajectory to reuse the 16 L-BFGS pairs.
    // Advance a session on one thread at a time. A new seed or ridge starts a new session.
    internal sealed class Session
    {
        private const int Memory = 16;
        private readonly bool realOnly;
        private readonly double ridge;
        private readonly Projection qr;
        private readonly Complex[] x, best;
        private Complex[] g;
        private Complex[]? p, trial, h;
        private readonly Complex[][] s, y;
        private readonly double[] rho = new double[Memory], alpha = new double[Memory];
        private int count;
        private double value, gamma = 1, bestRelative, bestCost;

        internal Session(double[] real, double[]? imaginary, double ridge)
        {
            ArgumentNullException.ThrowIfNull(real);
            if (real.Length is 0 or > 48 * 48 || real.Length % 48 != 0)
                throw new ArgumentException("Expected 1 to 48 terms of 48 coefficients each.", nameof(real));
            if (imaginary != null && imaginary.Length != real.Length)
                throw new ArgumentException("Factor lengths differ.", nameof(imaginary));
            if (!double.IsFinite(ridge) || ridge < 0)
                throw new ArgumentOutOfRangeException(nameof(ridge));

            realOnly = imaginary == null;
            this.ridge = ridge;
            int n = real.Length;
            best = new Complex[n];
            for (int i = 0; i < best.Length; i++)
            {
                best[i] = new(real[i], imaginary?[i] ?? 0);
                if (!Complex.IsFinite(best[i]))
                    throw new ArgumentException("Non-finite input coefficient.");
            }

            qr = new Projection(n / 48, ridge);
            x = (Complex[])best.Clone();
            // Only the free legs participate in the L-BFGS coordinates.
            for (int a = 0; a < x.Length; a += 48)
            {
                for (int b = a; b < a + 32; b += 16)
                {
                    double scale = 1 / Norm(x, b);
                    if (!(scale > 0) || !double.IsFinite(scale))
                        throw new ArithmeticException("Invalid A or B norm.");
                    for (int i = b; i < b + 16; i++)
                        x[i] *= scale;
                }
                Array.Clear(x, a + 32, 16);
            }

            bestRelative = Replay(best);
            bestCost = Objective(best, bestRelative, ridge);
            g = new Complex[n];
            value = qr.Evaluate(x, g);
            if (!double.IsFinite(value))
                throw new ArithmeticException("Initial QR failed. Check the A and B columns for linear dependence.");

            // Short sessions may never fill the L-BFGS history.
            s = new Complex[Memory][];
            y = new Complex[Memory][];
        }

        internal (double[] Real, double[] Imaginary, double Relative) Advance(int steps)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(steps);
            if (steps > 0)
                Minimize(steps);
            Complex[] result = qr.Factors;
            double relative = Replay(result);
            if (Math.Abs(relative - qr.Relative) > 1e-9 * Math.Max(1, relative))
                throw new ArithmeticException("QR residual disagrees with independent replay.");

            // Nearly singular projections can lose precision. Retain the lowest
            // regularized objective verified by independent contraction.
            double cost = Objective(result, relative, ridge);
            if (cost <= bestCost)
            {
                bestCost = cost;
                bestRelative = relative;
                result.CopyTo(best, 0);
            }

            var re = new double[best.Length];
            var im = new double[best.Length];
            for (int i = 0; i < best.Length; i++)
            {
                if (!Complex.IsFinite(best[i]) || (realOnly && best[i].Imaginary != 0))
                    throw new ArithmeticException("Invalid QR coefficient.");
                re[i] = best[i].Real;
                im[i] = best[i].Imaginary;
            }
            return (re, im, bestRelative);
        }

        private void Minimize(int steps)
        {
            // A zero-step projection never needs the line search buffers.
            int n = x.Length;
            p ??= new Complex[n];
            trial ??= new Complex[n];
            h ??= new Complex[n];
            // Bound total QR solves even if multiple steps need deep backtracking.
            long remaining = steps + steps / 2L + 60;
            for (int step = 0; step < steps && value > 1e-26; step++)
            {
                g.CopyTo(p, 0);
                int begin = Math.Max(count - Memory, 0);
                for (int i = count - 1; i >= begin; i--)
                {
                    int j = i % Memory;
                    alpha[j] = rho[j] * Dot(p, s[j]);
                    Axpy(p, y[j], -alpha[j]);
                }
                for (int i = 0; i < n; i++)
                    p[i] *= gamma;
                for (int i = begin; i < count; i++)
                {
                    int j = i % Memory;
                    Axpy(p, s[j], alpha[j] - rho[j] * Dot(y[j], p));
                }
                double slope = Dot(p, g);
                if (!(slope > 0) || !double.IsFinite(slope))
                    break;
                double scale = Math.Min(1, 1 / Math.Sqrt(Dot(p, p)));
                bool accepted = false;
                for (int line = 0; line < 60 && remaining-- > 0; line++, scale *= 0.5)
                {
                    for (int i = 0; i < n; i++)
                        trial[i] = x[i] - scale * p[i];
                    double next = qr.Evaluate(trial, h);
                    if (!(next < value && next <= value - 1e-4 * scale * slope))
                        continue;
                    int j = count % Memory;
                    double sy = 0, yy = 0;
                    for (int i = 0; i < n; i++)
                    {
                        Complex u = trial[i] - x[i], v = h[i] - g[i];
                        sy += u.Real * v.Real + u.Imaginary * v.Imaginary;
                        yy += Sq(v);
                    }
                    if (sy > 1e-30 && yy > 0 && double.IsFinite(sy / yy) && double.IsFinite(yy))
                    {
                        Complex[] deltaX = s[j] ??= new Complex[n];
                        Complex[] deltaG = y[j] ??= new Complex[n];
                        for (int i = 0; i < n; i++)
                        {
                            deltaX[i] = trial[i] - x[i];
                            deltaG[i] = h[i] - g[i];
                        }
                        gamma = sy / yy;
                        rho[j] = 1 / sy;
                        count++;
                    }
                    value = next;
                    trial.CopyTo(x, 0);
                    (g, h) = (h, g);
                    accepted = true;
                    break;
                }
                if (!accepted)
                {
                    // Recover the last accepted projection after a rejected trial.
                    if (!double.IsFinite(qr.Evaluate(x, g)))
                        throw new ArithmeticException("Final QR failed.");
                    break;
                }
            }
        }
    }

    // With unit A and B, the squared product norm is the squared norm of C.
    private static double Objective(Complex[] x, double relative, double ridge)
    {
        double cost = 64 * relative * relative;
        if (ridge > 0)
            for (int a = 0; a < x.Length; a += 48)
            {
                double term = Norm(x, a) * Norm(x, a + 16) * Norm(x, a + 32);
                cost += ridge * term * term;
            }
        if (!double.IsFinite(cost))
            throw new ArithmeticException("Non-finite QR objective.");
        return cost;
    }

    // Reassociate the products and reverse term order to check all 4,096 entries.
    internal static double Replay(ReadOnlySpan<double> re, ReadOnlySpan<double> im)
    {
        if (re.Length != im.Length || re.IsEmpty || re.Length % 48 != 0)
            throw new ArgumentException("Expected complex triples");
        Span<Complex> x = re.Length <= 48 * 48 ? stackalloc Complex[re.Length] : new Complex[re.Length];
        for (int i = 0; i < x.Length; i++)
            x[i] = new(re[i], im[i]);
        return Replay(x);
    }

    // Process pairs of k coordinates together, retaining the scalar addition
    // order both within each coordinate and for the final sum of squares.
    private static double Replay(ReadOnlySpan<Complex> x)
    {
        Span<Complex> row = stackalloc Complex[16];
        var pairs = MemoryMarshal.Cast<Complex, Vector256<double>>(row);
        double total = 0;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                row.Clear();
                for (int t = x.Length - 48; t >= 0; t -= 48)
                {
                    var a = new ComplexScale(x[t + i]);
                    var b = new ComplexScale(x[t + 16 + j]);
                    var c = MemoryMarshal.Cast<Complex, Vector256<double>>(x.Slice(t + 32, 16));
                    for (int k = 0; k < pairs.Length; k++)
                        pairs[k] += a.Multiply(b.Multiply(c[k]));
                }
                if (i % 4 == j / 4)
                    row[4 * (j % 4) + i / 4] -= Complex.One;
                foreach (var z in row)
                    total += Sq(z);
            }
        if (!double.IsFinite(total))
            throw new ArithmeticException("Non-finite tensor residual.");
        return Math.Sqrt(total) / 8;
    }

    private readonly struct ComplexScale(Complex z)
    {
        private readonly Vector256<double> real = Vector256.Create(z.Real);
        private readonly Vector256<double> imag = Vector256.Create(-z.Imaginary, z.Imaginary, -z.Imaginary, z.Imaginary);

        internal Vector256<double> Multiply(Vector256<double> pair) =>
            real * pair + imag * Vector256.Shuffle(pair, Swap);
    }

    // All arrays use even offsets and lengths in complex units.
    // Expose the permutation to the JIT as a constant shuffle mask.
    private static Vector256<long> Swap => Vector256.Create(1L, 0, 3, 2);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ref double First(Complex[] a) => ref Unsafe.As<Complex, double>(ref MemoryMarshal.GetArrayDataReference(a));

    private struct ComplexDot
    {
        private Vector256<double> re, im;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void Add(Vector256<double> x, Vector256<double> y)
        {
            re += x * y;
            im += x * Vector256.Shuffle(y, Swap);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal readonly Complex Sum() => new(Vector256.Sum(re), (im[0] - im[1]) + (im[2] - im[3]));
    }

    // x^H y
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Complex Inner(Complex[] x, int a, Complex[] y, int b, int n)
    {
        ComplexDot sum = default;
        ref double u = ref Unsafe.Add(ref First(x), 2 * a);
        ref double v = ref Unsafe.Add(ref First(y), 2 * b);
        for (nuint i = 0; i < (nuint)(2 * n); i += 4)
        {
            var l = Vector256.LoadUnsafe(ref u, i);
            var r = Vector256.LoadUnsafe(ref v, i);
            sum.Add(l, r);
        }
        return sum.Sum();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Add(Complex[] y, int b, Complex[] x, int a, int n, Complex s)
    {
        var re = Vector256.Create(s.Real);
        var im = Vector256.Create(-s.Imaginary, s.Imaginary, -s.Imaginary, s.Imaginary);
        ref double u = ref Unsafe.Add(ref First(x), 2 * a);
        ref double v = ref Unsafe.Add(ref First(y), 2 * b);
        nuint i = 0;
        nuint length = (nuint)(2 * n);
        if (Vector512.IsHardwareAccelerated)
        {
            var swap = Vector512.Create(1L, 0, 3, 2, 5, 4, 7, 6);
            var re512 = Vector512.Create(re, re);
            var im512 = Vector512.Create(im, im);
            for (; i + 8 <= length; i += 8)
            {
                var l = Vector512.LoadUnsafe(ref u, i);
                var r = Vector512.LoadUnsafe(ref v, i);
                (r + (l * re512 + Vector512.Shuffle(l, swap) * im512)).StoreUnsafe(ref v, i);
            }
        }
        // Each reflector has an even number of complex entries.
        for (; i < length; i += 4)
        {
            var l = Vector256.LoadUnsafe(ref u, i);
            var r = Vector256.LoadUnsafe(ref v, i);
            (r + (l * re + Vector256.Shuffle(l, Swap) * im)).StoreUnsafe(ref v, i);
        }
    }

    private static double Dot(Complex[] x, Complex[] y) => Inner(x, 0, y, 0, x.Length).Real;

    // Keep the multiply inside the contraction loops, with the same operands
    // and rounding order as Complex.operator *.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Complex Product(Complex x, Complex y) =>
        new(x.Real * y.Real - x.Imaginary * y.Imaginary, x.Real * y.Imaginary + x.Imaginary * y.Real);

    private static double Sq(Complex z) => z.Real * z.Real + z.Imaginary * z.Imaginary;
    private static double Norm(Complex[] x, int a) => Math.Sqrt(Inner(x, a, x, a, 16).Real);
    private static void Axpy(Complex[] y, Complex[] x, double s) => Add(y, 0, x, 0, x.Length, s);
    private static readonly Complex[] Target = MakeTarget();

    private static Complex[] MakeTarget()
    {
        var t = new Complex[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    t[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;
        return t;
    }

    // Term-major A_ij, B_jk, C_ki. No conjugation in the trilinear product.
    private static double Residual(Complex[] x, Complex[] e)
    {
        Array.Clear(e, 0, Target.Length);
        for (int a = 0; a < x.Length; a += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    Add(e, 256 * i + 16 * j, x, a + 32, 16, Product(x[a + i], x[a + 16 + j]));
        Add(e, 0, Target, 0, Target.Length, -1);
        return Inner(e, 0, e, 0, Target.Length).Real / 2;
    }

    private static void Adjoint(Complex[] x, Complex[] e, Complex[] g)
    {
        Array.Clear(g);
        for (int a = 0; a < x.Length; a += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int u = a + i, v = a + 16 + j, k = 256 * i + 16 * j;
                    Complex contraction = Inner(x, a + 32, e, k, 16);
                    g[u] += Product(Complex.Conjugate(x[v]), contraction);
                    g[v] += Product(Complex.Conjugate(x[u]), contraction);
                }
    }

    private sealed class Projection(int rank, double ridge)
    {
        private static int Rows(int rank, double ridge) => ridge == 0 ? 256 : 256 + rank + (rank & 1);
        private readonly int rows = Rows(rank, ridge);
        public readonly Complex[] Factors = new Complex[48 * rank];

        // Apply reflectors to the 16 right-hand sides alongside the design columns.
        // Zeroing the leading part of each reflector keeps the SIMD range even.
        private bool Solve(Complex[] x, Complex[] h)
        {
            Array.Clear(h, 0, rows * (rank + 16));
            for (int t = 0; t < rank; t++)
            {
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                        h[t * rows + 16 * i + j] = Product(x[48 * t + i], x[48 * t + 16 + j]);
                if (ridge != 0)
                    h[t * rows + 256 + t] = Math.Sqrt(ridge);
            }
            for (int i = 0; i < 256; i++)
                for (int k = 0; k < 16; k++)
                    h[(rank + k) * rows + i] = Target[16 * i + k];

            for (int t = 0; t < rank; t++)
            {
                int a = t * rows, p = a + t;
                Complex pivot = h[p];
                int start = t & ~1;
                Complex saved = start == t ? 0 : h[p - 1];
                if (start != t)
                    h[p - 1] = 0;
                double norm = Math.Sqrt(Inner(h, a + start, h, a + start, rows - start).Real);
                if (!(norm > 1e-14) || !double.IsFinite(norm))
                    return false;
                double mag = Complex.Abs(pivot);
                Complex diag = mag == 0 ? -norm : pivot * (-norm / mag);
                h[p] = pivot - diag;
                double beta = -1 / (norm * (norm + mag));
                ApplyReflector(h, t, start, beta);
                if (start != t)
                    h[p - 1] = saved;
                h[p] = diag;
            }
            for (int t = rank - 1; t >= 0; t--)
                for (int k = 0; k < 16; k++)
                {
                    Complex s = h[(rank + k) * rows + t];
                    for (int j = t + 1; j < rank; j++)
                        s -= Product(h[j * rows + t], x[48 * j + 32 + k]);
                    x[48 * t + 32 + k] = s / h[t * rows + t];
                }
            return true;
        }

        // Each following column is independent. Project two at a time to
        // reuse the reflector and give each inner product its own accumulator.
        private void ApplyReflector(Complex[] h, int t, int start, double beta)
        {
            int a = t * rows + start;
            int col = t + 1;
            int n = rows - start;
            var reflector = MemoryMarshal.Cast<Complex, Vector256<double>>(h.AsSpan(a, n));
            for (; col + 1 < rank + 16; col += 2)
            {
                int b = col * rows + start;
                var first = MemoryMarshal.Cast<Complex, Vector256<double>>(h.AsSpan(b, n));
                var second = MemoryMarshal.Cast<Complex, Vector256<double>>(h.AsSpan(b + rows, n));
                ComplexDot left = default, right = default;
                for (int i = 0; i < reflector.Length; i++)
                {
                    var v = reflector[i];
                    left.Add(v, first[i]);
                    right.Add(v, second[i]);
                }
                Add(h, b, h, a, n, beta * left.Sum());
                Add(h, b + rows, h, a, n, beta * right.Sum());
            }
            if (col < rank + 16)
            {
                int b = col * rows + start;
                Add(h, b, h, a, n, beta * Inner(h, a, h, b, n));
            }
        }

        public double Relative { get; private set; }

        // Optimize through normalization of the free legs. The solved leg is stationary.
        public double Evaluate(Complex[] x, Complex[] g)
        {
            var f = Factors;
            Span<double> scale = stackalloc double[3 * rank];
            for (int a = 0; a < x.Length; a += 48)
                for (int b = a; b < a + 32; b += 16)
                {
                    double inverse = 1 / Norm(x, b);
                    if (!(inverse > 0) || !double.IsFinite(inverse))
                        return double.PositiveInfinity;
                    scale[b / 16] = inverse;
                    for (int i = b; i < b + 16; i++)
                        f[i] = x[i] * inverse;
                }
            // After back substitution the reflector matrix can hold the residual.
            // Its 16 right-hand sides alone occupy at least 4,096 entries.
            double loss;
            Complex[] matrix = ArrayPool<Complex>.Shared.Rent(rows * (rank + 16));
            try
            {
                if (!Solve(f, matrix))
                    return double.PositiveInfinity;
                loss = Residual(f, matrix);
                Relative = Math.Sqrt(2 * loss) / 8;
                Adjoint(f, matrix, g);
            }
            finally
            {
                ArrayPool<Complex>.Shared.Return(matrix);
            }
            for (int a = 0; a < x.Length; a += 48)
            {
                for (int b = a; b < a + 32; b += 16)
                {
                    double radial = Inner(f, b, g, b, 16).Real;
                    for (int i = b; i < b + 16; i++)
                        g[i] = (g[i] - radial * f[i]) * scale[b / 16];
                }
                loss += 0.5 * ridge * Inner(f, a + 32, f, a + 32, 16).Real;
            }
            return double.IsFinite(Dot(g, g)) ? loss : double.PositiveInfinity;
        }
    }
}
