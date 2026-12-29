using System.Numerics;

internal static partial class LiveComplex
{
    private readonly record struct Line(Complex[] Direction, double Error);

    private static void Multiply(ReadOnlySpan<Complex> a, ReadOnlySpan<Complex> b, Span<Complex> result)
    {
        for (int i = 0; i < 16; i += 4)
            for (int j = 0; j < 4; j++)
                result[i + j] = a[i] * b[j] + a[i + 1] * b[j + 4]
                    + a[i + 2] * b[j + 8] + a[i + 3] * b[j + 12];
    }

    private static Complex[]? Inverse(Complex[] matrix)
    {
        var a = (Complex[])matrix.Clone();
        var inverse = new Complex[16];
        for (int i = 0; i < 4; i++)
            inverse[5 * i] = 1;
        for (int i = 0; i < 4; i++)
        {
            int p = i;
            for (int j = i + 1; j < 4; j++)
                if (Square(a[4 * j + i]) > Square(a[4 * p + i]))
                    p = j;
            Complex pivot = a[4 * p + i];
            if (!(Square(pivot) > 1e-24))
                return null;
            for (int j = 0; j < 4; j++)
            {
                int r = 4 * i + j, s = 4 * p + j;
                (a[r], a[s]) = (a[s], a[r]);
                (inverse[r], inverse[s]) = (inverse[s], inverse[r]);
                a[r] /= pivot;
                inverse[r] /= pivot;
            }
            for (int row = 0; row < 16; row += 4)
            {
                if (row == 4 * i)
                    continue;
                Complex scale = a[row + i];
                for (int j = 0; j < 4; j++)
                {
                    a[row + j] -= scale * a[4 * i + j];
                    inverse[row + j] -= scale * inverse[4 * i + j];
                }
            }
        }
        return matrix.Sum(Square) * inverse.Sum(Square) < 1e14 ? inverse : null;
    }

    // For X = u v^T take a strong column and project all columns onto it.
    // The Hermitian projection extracts v, which transforms as a covector.
    private static void Extract(ReadOnlySpan<Complex> x, List<Line> primal, List<Line> dual)
    {
        int pivot = 0;
        double peak = 0;
        for (int j = 0; j < 4; j++)
        {
            double length = Square(x[j]) + Square(x[4 + j]) + Square(x[8 + j]) + Square(x[12 + j]);
            if (length > peak)
                (peak, pivot) = (length, j);
        }
        if (!(peak > 1e-16))
            return;
        Span<Complex> u = stackalloc Complex[4], v = stackalloc Complex[4];
        double scale = 1 / Math.Sqrt(peak);
        for (int i = 0; i < 4; i++)
            u[i] = x[4 * i + pivot] * scale;
        double error = 0, norm = 0;
        for (int j = 0; j < 4; j++)
        {
            Complex z = 0;
            for (int i = 0; i < 4; i++)
                z += Complex.Conjugate(u[i]) * x[4 * i + j];
            v[j] = z;
            norm += Square(z);
            for (int i = 0; i < 4; i++)
                error += Square(x[4 * i + j] - u[i] * z);
            if (error > .01 * peak)
                return;
        }
        error = Math.Sqrt(error / norm);
        scale = 1 / Math.Sqrt(norm);
        for (int i = 0; i < 4; i++)
            v[i] *= scale;
        Retain(primal, u, error);
        Retain(dual, v, error);
    }

    private static void Retain(List<Line> lines, ReadOnlySpan<Complex> v, double error)
    {
        int worst = 0;
        for (int k = 0; k < lines.Count; k++)
        {
            Complex dot = 0;
            for (int i = 0; i < 4; i++)
                dot += Complex.Conjugate(lines[k].Direction[i]) * v[i];
            if (Square(dot) > 1 - 1e-10)
            {
                if (error < lines[k].Error)
                    lines[k] = new(v.ToArray(), error);
                return;
            }
            if (lines[k].Error > lines[worst].Error)
                worst = k;
        }
        if (lines.Count < 48)
            lines.Add(new(v.ToArray(), error));
        else if (error < lines[worst].Error)
            lines[worst] = new(v.ToArray(), error);
    }

    private static Complex[]? Basis(List<Line> lines, List<Line> dual)
    {
        // Dense ill-conditioned gauges can make a higher-rank matrix look
        // nearly rank one. Prefer lines resolved at working precision.
        if (lines.Count(p => p.Error < 1e-10) >= 4)
            lines.RemoveAll(p => p.Error >= 1e-10);
        if (dual.Count(p => p.Error < 1e-10) >= 4)
            dual.RemoveAll(p => p.Error >= 1e-10);
        var basis = new Complex[16];
        Span<Complex> orthogonal = stackalloc Complex[16], v = stackalloc Complex[4];
        for (int col = 0; col < 4; col++)
        {
            double best = 0;
            foreach (var (direction, error) in lines)
            {
                direction.CopyTo(v);
                for (int j = 0; j < col; j++)
                {
                    Complex dot = 0;
                    for (int i = 0; i < 4; i++)
                        dot += Complex.Conjugate(orthogonal[4 * j + i]) * v[i];
                    for (int i = 0; i < 4; i++)
                        v[i] -= dot * orthogonal[4 * j + i];
                }
                double length = Math.Sqrt(Square(v[0]) + Square(v[1]) + Square(v[2]) + Square(v[3]));
                double score = length / (1 + 1000 * error);
                if (length < 1e-7 || score <= best)
                    continue;
                best = score;
                for (int i = 0; i < 4; i++)
                {
                    basis[4 * i + col] = direction[i];
                    orthogonal[4 * col + i] = v[i] / length;
                }
            }
            if (best == 0)
                return null;
        }
        if (Inverse(basis) is not { } inverse)
            return null;

        // A fifth point determines relative column scales on its support.
        // In dual coordinates use B^T (no conjugation) and reciprocal ratios.
        var edges = new (double Strength, Complex Ratio)[4, 4];
        void Connect(List<Line> points, bool covector)
        {
            Span<Complex> z = stackalloc Complex[4];
            foreach (var (direction, error) in points)
            {
                double peak = 0;
                for (int i = 0; i < 4; i++)
                {
                    z[i] = 0;
                    for (int j = 0; j < 4; j++)
                        z[i] += (covector ? basis[4 * j + i] : inverse[4 * i + j]) * direction[j];
                    peak = Math.Max(peak, z[i].Magnitude);
                }
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        double strength = Math.Min(z[i].Magnitude, z[j].Magnitude) / peak;
                        double score = strength / (1 + 1000 * error);
                        if (i != j && strength > 1e-7 && score > edges[i, j].Strength)
                            edges[i, j] = (score, covector ? z[i] / z[j] : z[j] / z[i]);
                    }
            }
        }
        Connect(lines, false);
        Connect(dual, true);
        Span<Complex> scales = [1, 0, 0, 0];
        for (int k = 1; k < 4; k++)
        {
            int next = -1;
            double best = 0;
            Complex value = 0;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    if (scales[i] == 0 || scales[j] != 0 || edges[i, j].Strength <= best)
                        continue;
                    best = edges[i, j].Strength;
                    next = j;
                    value = scales[i] * edges[i, j].Ratio;
                }
            if (next < 0)
                return null;
            scales[next] = value;
        }
        for (int i = 0; i < 16; i++)
            basis[i] *= scales[i % 4];
        return basis;
    }

    private static Complex[]? Frame(Complex[] x, bool products)
    {
        List<Line>[] primal = [[], [], []], dual = [[], [], []];
        var normalized = new Complex[x.Length];
        for (int t = 0; t < x.Length; t += 16)
        {
            double peak = 0;
            for (int i = t; i < t + 16; i++)
                peak = Math.Max(peak, x[i].Magnitude);
            if (peak == 0)
                continue;
            for (int i = t; i < t + 16; i++)
                normalized[i] = x[i] / peak;
        }
        Span<Complex> temp = stackalloc Complex[16];
        Complex[][] basis = new Complex[3][], inverse = new Complex[3][];
        for (int i = 0; i < 3; i++)
        {
            int j = (i + 1) % 3;
            for (int a = 16 * i; a < x.Length; a += 48)
            {
                var leg = normalized.AsSpan(a, 16);
                if (!products)
                    Extract(leg, primal[i], dual[j]);
                else
                    for (int b = 16 * j; b < x.Length; b += 48)
                    {
                        // The shared basis cancels between adjacent legs.
                        Multiply(leg, normalized.AsSpan(b, 16), temp);
                        Extract(temp, primal[i], dual[(j + 1) % 3]);
                    }
            }
        }
        for (int i = 0; i < 3; i++)
        {
            if (Basis(primal[i], dual[i]) is not { } b || Inverse(b) is not { } inv)
                return null;
            basis[i] = b;
            inverse[i] = inv;
        }
        var result = new Complex[x.Length];
        for (int a = 0; a < x.Length; a += 16)
        {
            int i = a / 16 % 3;
            Multiply(inverse[i], x.AsSpan(a, 16), temp);
            Multiply(temp, basis[(i + 1) % 3], result.AsSpan(a, 16));
        }
        return result;
    }
}
