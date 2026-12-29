global using static Tensor;
global using Z = System.Numerics.Complex;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

static class Tensor
{
    // All arrays use even offsets and lengths in complex units.
    static readonly Vector256<long> Swap = Vector256.Create(1L, 0, 3, 2);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static ref double First(Z[] a) => ref Unsafe.As<Z, double>(ref MemoryMarshal.GetArrayDataReference(a));

    // x^H y
    public static Z Inner(Z[] x, int a, Z[] y, int b, int n)
    {
        var re = Vector256<double>.Zero;
        var im = re;
        ref double u = ref Unsafe.Add(ref First(x), 2 * a);
        ref double v = ref Unsafe.Add(ref First(y), 2 * b);
        for (nuint i = 0; i < (nuint)(2 * n); i += 4)
        {
            var l = Vector256.LoadUnsafe(ref u, i);
            var r = Vector256.LoadUnsafe(ref v, i);
            re += l * r;
            im += l * Vector256.Shuffle(r, Swap);
        }
        return new(Vector256.Sum(re), (im[0] - im[1]) + (im[2] - im[3]));
    }

    public static void Add(Z[] y, int b, Z[] x, int a, int n, Z s)
    {
        var re = Vector256.Create(s.Real);
        var im = Vector256.Create(-s.Imaginary, s.Imaginary, -s.Imaginary, s.Imaginary);
        ref double u = ref Unsafe.Add(ref First(x), 2 * a);
        ref double v = ref Unsafe.Add(ref First(y), 2 * b);
        for (nuint i = 0; i < (nuint)(2 * n); i += 4)
        {
            var l = Vector256.LoadUnsafe(ref u, i);
            var r = Vector256.LoadUnsafe(ref v, i);
            (r + (l * re + Vector256.Shuffle(l, Swap) * im)).StoreUnsafe(ref v, i);
        }
    }

    public static double Dot(Z[] x, Z[] y) => Inner(x, 0, y, 0, x.Length).Real;
    public static double Sq(Z z) => z.Real * z.Real + z.Imaginary * z.Imaginary;
    public static double Norm(Z[] x, int a) => Math.Sqrt(Inner(x, a, x, a, 16).Real);
    public static void Axpy(Z[] y, Z[] x, double s) => Add(y, 0, x, 0, x.Length, s);
    public static readonly Z[] Target = MakeTarget();

    static Z[] MakeTarget()
    {
        var t = new Z[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    t[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;
        return t;
    }

    // Term-major A_ij, B_jk, C_ki. No conjugation in the trilinear product.
    public static double Residual(Z[] x, Z[] e)
    {
        Array.Clear(e);
        for (int a = 0; a < x.Length; a += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    Add(e, 256 * i + 16 * j, x, a + 32, 16, x[a + i] * x[a + 16 + j]);
        Axpy(e, Target, -1);
        return Dot(e, e) / 2;
    }

    public static void Jacobian(Z[] x, Z[] d, Z[] y)
    {
        Array.Clear(y);
        for (int a = 0; a < x.Length; a += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int u = a + i, v = a + 16 + j, k = 256 * i + 16 * j;
                    Add(y, k, x, a + 32, 16, d[u] * x[v] + x[u] * d[v]);
                    Add(y, k, d, a + 32, 16, x[u] * x[v]);
                }
    }

    public static void Adjoint(Z[] x, Z[] e, Z[] g, bool full)
    {
        Array.Clear(g);
        for (int a = 0; a < x.Length; a += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    int u = a + i, v = a + 16 + j, k = 256 * i + 16 * j;
                    Z z = Inner(x, a + 32, e, k, 16);
                    g[u] += Z.Conjugate(x[v]) * z;
                    g[v] += Z.Conjugate(x[u]) * z;
                    if (full)
                        Add(g, a + 32, e, k, 16, Z.Conjugate(x[u] * x[v]));
                }
    }

    public static void Balance(Z[] x, bool project)
    {
        for (int a = 0; a < x.Length; a += 48)
        {
            double u = Norm(x, a), v = Norm(x, a + 16), w = Norm(x, a + 32);
            double h = project ? 1 : Math.Cbrt(u * v * w);
            for (int i = 0; i < 16; i++)
            {
                x[a + i] *= h / u;
                x[a + i + 16] *= h / v;
                x[a + i + 32] *= project ? u * v : h / w;
            }
        }
    }
}

sealed class Projection(int rank, double ridge)
{
    readonly int rows = ridge == 0 ? 256 : 256 + rank + (rank & 1);
    readonly Z[] matrix = new Z[(ridge == 0 ? 256 : 256 + rank + (rank & 1)) * (rank + 16)];
    readonly Z[] factors = new Z[48 * rank];
    readonly double[] scale = new double[48 * rank];
    readonly Z[] e = new Z[4096];

    // Apply reflectors to the 16 right-hand sides alongside the design columns.
    // Zeroing the leading part of each reflector keeps the SIMD range even.
    public bool Solve(Z[] x)
    {
        var h = matrix;
        Array.Clear(h);
        for (int t = 0; t < rank; t++)
        {
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    h[t * rows + 16 * i + j] = x[48 * t + i] * x[48 * t + 16 + j];
            if (ridge != 0)
                h[t * rows + 256 + t] = Math.Sqrt(ridge);
        }
        for (int i = 0; i < 256; i++)
            for (int k = 0; k < 16; k++)
                h[(rank + k) * rows + i] = Target[16 * i + k];

        for (int t = 0; t < rank; t++)
        {
            int a = t * rows, p = a + t;
            Z z = h[p];
            int start = t & ~1;
            Z saved = start == t ? 0 : h[p - 1];
            if (start != t)
                h[p - 1] = 0;
            double norm = Math.Sqrt(Inner(h, a + start, h, a + start, rows - start).Real);
            if (!(norm > 1e-14))
                return false;
            double mag = Z.Abs(z);
            Z diag = mag == 0 ? -norm : z * (-norm / mag);
            h[p] = z - diag;
            double beta = -1 / (norm * (norm + mag));
            for (int j = t + 1; j < rank + 16; j++)
            {
                int b = j * rows + start;
                Z s = beta * Inner(h, a + start, h, b, rows - start);
                Add(h, b, h, a + start, rows - start, s);
            }
            if (start != t)
                h[p - 1] = saved;
            h[p] = diag;
        }
        for (int t = rank - 1; t >= 0; t--)
            for (int k = 0; k < 16; k++)
            {
                Z s = h[(rank + k) * rows + t];
                for (int j = t + 1; j < rank; j++)
                    s -= h[j * rows + t] * x[48 * j + 32 + k];
                x[48 * t + 32 + k] = s / h[t * rows + t];
            }
        return true;
    }

    // Optimize through normalization of the free legs. The solved leg is stationary.
    public double Evaluate(Z[] x, Z[] g)
    {
        var f = factors;
        for (int a = 0; a < x.Length; a += 48)
            for (int b = a; b < a + 32; b += 16)
            {
                scale[b] = 1 / Norm(x, b);
                for (int i = b; i < b + 16; i++)
                    f[i] = x[i] * scale[b];
            }
        if (!Solve(f))
            return double.PositiveInfinity;
        double loss = Residual(f, e);
        Adjoint(f, e, g, false);
        for (int a = 0; a < x.Length; a += 48)
        {
            for (int b = a; b < a + 32; b += 16)
            {
                double radial = Inner(f, b, g, b, 16).Real;
                for (int i = b; i < b + 16; i++)
                    g[i] = (g[i] - radial * f[i]) * scale[b];
            }
            loss += 0.5 * ridge * Inner(f, a + 32, f, a + 32, 16).Real;
        }
        return loss;
    }
}

