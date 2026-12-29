internal static partial class RankGpu
{
    private const int ShearMode = 9;
    private readonly record struct Shear(int First, int Second, int A, int B, int C, double Projection, double Step);

    // For a,b,c and d,e,f, replace b by b+t*e and f by f-t*k*c.
    // The additional product (k*d-a), t*e, c cancels the change exactly.
    private static void ApplyShear(Span<double> factors, Shear move)
    {
        Span<double> extra = factors[^Width..];
        int first = move.First * Width, second = move.Second * Width;
        for (int i = 0; i < 16; i++)
        {
            int a = 16 * move.A + i, b = 16 * move.B + i, c = 16 * move.C + i;
            extra[a] = move.Projection * factors[second + a] - factors[first + a];
            extra[b] = move.Step * factors[second + b];
            extra[c] = factors[first + c];
            factors[first + b] += extra[b];
            factors[second + c] -= move.Step * move.Projection * extra[c];
        }
    }

    private static Shear ChooseShear(ReadOnlySpan<double> input, Random random)
    {
        int rank = input.Length / Width;
        Span<double> squares = stackalloc double[3 * rank];
        int largest = 0;
        double largestNorm = -1;
        for (int term = 0; term < rank; term++)
        {
            double size = 1;
            for (int leg = 0; leg < 3; leg++)
            {
                double sum = 0;
                for (int i = 0; i < 16; i++)
                {
                    double value = input[term * Width + leg * 16 + i];
                    sum += value * value;
                }
                squares[term * 3 + leg] = sum;
                size *= sum;
            }
            if (size > largestNorm)
            {
                largest = term;
                largestNorm = size;
            }
        }
        Span<double> dot = stackalloc double[3];
        Shear best = new(0, 1, 0, 1, 2, 0, 0);
        double gain = double.NegativeInfinity;
        for (int trial = 0; trial < 96; trial++)
        {
            int first = trial < 32 ? largest : random.Next(rank);
            int second = random.Next(rank - 1);
            if (second >= first)
                second++;
            for (int leg = 0; leg < 3; leg++)
            {
                double sum = 0;
                for (int i = 16 * leg; i < 16 * (leg + 1); i++)
                    sum += input[first * Width + i] * input[second * Width + i];
                dot[leg] = sum;
            }
            ReadOnlySpan<double> x = squares.Slice(first * 3, 3), y = squares.Slice(second * 3, 3);
            for (int a = 0; a < 3; a++)
                for (int direction = 1; direction <= 2; direction++)
                {
                    int b = (a + direction) % 3, c = 3 - a - b;
                    double denominator = 2 * x[a] * y[b] * x[c];
                    if (denominator < 1e-20 || y[a] < 1e-20)
                        continue;
                    double k = dot[a] / y[a];
                    // Minimize the sum of squared norms, then rank proposals by the sum of norms.
                    double t = (dot[a] * y[b] * dot[c] - x[a] * x[c] * dot[b]) / denominator;
                    t *= .65 + .45 * random.NextDouble();
                    if (Math.Abs(t) < 1e-12)
                        continue;
                    double old = Math.Sqrt(x[a] * x[b] * x[c]) + Math.Sqrt(y[a] * y[b] * y[c]);
                    double left = x[a] * x[c] * (x[b] + 2 * t * dot[b] + t * t * y[b]);
                    double right = y[a] * y[b] * (y[c] - 2 * t * k * dot[c] + t * t * k * k * x[c]);
                    double correction = (x[a] - k * dot[a]) * t * t * y[b] * x[c];
                    double change = old - Math.Sqrt(Math.Max(0, left)) - Math.Sqrt(Math.Max(0, right)) - Math.Sqrt(Math.Max(0, correction));
                    if (change > gain)
                    {
                        best = new(first, second, a, b, c, k, t);
                        gain = change;
                    }
                }
        }
        return best;
    }

    private static double FitShears(Batch batch, Options options, int rank, int round, Progress progress)
    {
        int[] lanes = Enumerable.Range(0, batch.Shear.Length).Where(i => batch.Shear[i]).ToArray();
        if (lanes.Length == 0)
            return 0;
        int size = (rank + 1) * Width;
        Batch enlarged = Batch.Create(lanes.Length, rank + 1);
        Random random = new(unchecked(options.Seed + round * 6151 + rank * 541));
        for (int index = 0; index < lanes.Length; index++)
        {
            Span<double> terms = enlarged.Factors.AsSpan(index * size, size);
            ReadOnlySpan<double> seed = batch.Factors.AsSpan(lanes[index] * rank * Width, rank * Width);
            seed.CopyTo(terms);
            ApplyShear(terms, ChooseShear(seed, random));
            if (NormRatio(terms) < NormRatio(seed))
                progress.ShearReductions++;
            enlarged.Policies[index] = index % 2 == 0 ? 8 : 0;
        }
        progress.ShearStarts += lanes.Length;
        Batch endpoint = Batch.Create(lanes.Length, rank + 1);
        double time = Solve(enlarged, rank + 1, Math.Clamp(options.Sweeps / 4, 1, 64), options.Penalty, endpoint);
        for (int index = 0; index < lanes.Length; index++)
        {
            ReadOnlySpan<double> terms = endpoint.Factors.AsSpan(index * size, size);
            int remove = 0;
            double smallest = double.PositiveInfinity;
            for (int offset = 0; offset < size; offset += Width)
            {
                double norm = TermNorm(terms, offset);
                if (norm < smallest)
                {
                    remove = offset;
                    smallest = norm;
                }
            }
            Span<double> target = batch.Factors.AsSpan(lanes[index] * rank * Width, rank * Width);
            terms[..remove].CopyTo(target);
            terms[(remove + Width)..].CopyTo(target[remove..]);
            if (smallest > 0)
                Absorb(terms.Slice(remove, Width), target);
        }
        return time;
    }
}
