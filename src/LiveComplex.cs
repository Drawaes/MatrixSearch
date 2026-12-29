using System.Numerics;

internal static partial class LiveComplex
{
    // Each block contains U_ij, V_jk, W_ki. The optional certificate is a
    // separate exact decomposition, in LiveGauge's 720720 units per leg.
    internal static (double[] Real, double[] Imaginary, double Relative, int[]? Proof) Recover(
        double[] real, double[] imaginary)
    {
        ArgumentNullException.ThrowIfNull(real);
        if (real.Length is 0 or > 48 * 48 || real.Length % 48 != 0)
            throw new ArgumentException("Expected 1 to 48 triples of 4x4 matrices.", nameof(real));
        if (imaginary != null && imaginary.Length != real.Length)
            throw new ArgumentException("Factor lengths differ.", nameof(imaginary));

        var input = new Complex[real.Length];
        for (int i = 0; i < input.Length; i++)
        {
            // Checkpoints predating complex starts can have a null imaginary field.
            input[i] = new(real[i], imaginary?[i] ?? 0);
            if (!Complex.IsFinite(input[i]))
                throw new ArgumentException("Non-finite coefficient.");
        }

        var original = new Complex[4096];
        double initial = Replay(input, original);
        if (!double.IsFinite(initial))
            throw new ArithmeticException("Non-finite tensor residual.");
        double relative = initial;
        Complex[] best = input;
        double bestScore = ImaginaryFraction(input);
        int[]? proof = null;
        var replay = new Complex[4096];

        void Consider(Complex[] x)
        {
            AlignPhases(x);
            double score = ImaginaryFraction(x);
            if (!double.IsFinite(score))
                return;

            // A nearly real frame supplies a hypothesis only. LiveGauge verifies
            // all 4096 integer equations, including after missing-leg completion.
            if (proof == null && score < .05 && x.Length >= 46 * 48)
                proof = LiveGauge.Recover(Array.ConvertAll(x, z => z.Real));

            if (score >= bestScore)
                return;
            double error = Replay(x, replay);
            // GL(4,C)^3 fixes the target. On an approximate decomposition it
            // also acts on the residual, so compare the entire complex tensor.
            double drift = 0;
            for (int i = 0; i < replay.Length; i++)
                drift += Square(replay[i] - original[i]);
            if (!(Math.Sqrt(drift) / 8 <= 1e-11 * Math.Max(1, initial)))
                return;
            best = x;
            bestScore = score;
            relative = error;
        }

        Consider((Complex[])input.Clone());
        if (bestScore > 1e-13)
        {
            if (Frame(input, products: false) is { } direct)
                Consider(direct);
            if (proof == null && bestScore > 1e-13 && Frame(input, products: true) is { } products)
                Consider(products);
        }
        return (Array.ConvertAll(best, z => z.Real), Array.ConvertAll(best, z => z.Imaginary), relative, proof);
    }

    private static double Square(Complex z) => z.Real * z.Real + z.Imaginary * z.Imaginary;

    // Give every nonzero leg equal weight regardless of reciprocal term scalings.
    private static double ImaginaryFraction(Complex[] x)
    {
        double total = 0;
        for (int a = 0; a < x.Length; a += 16)
        {
            double norm = 0, imag = 0;
            for (int j = a; j < a + 16; j++)
            {
                norm += Square(x[j]);
                imag += x[j].Imaginary * x[j].Imaginary;
            }
            if (norm != 0)
                total += imag / norm;
        }
        return Math.Sqrt(total * 16 / x.Length);
    }

    private static void AlignPhases(Complex[] x)
    {
        Span<Complex> moments = stackalloc Complex[3], phases = stackalloc Complex[3];
        for (int t = 0; t < x.Length; t += 48)
        {
            for (int leg = 0; leg < 3; leg++)
            {
                Complex sum = 0;
                double norm = 0;
                int a = t + 16 * leg;
                for (int j = a; j < a + 16; j++)
                {
                    sum += x[j] * x[j];
                    norm += Square(x[j]);
                }
                moments[leg] = norm > 0 ? sum / norm : 0;
                phases[leg] = leg < 2 ? Complex.FromPolarCoordinates(1, -.5 * moments[leg].Phase)
                    : Complex.One / (phases[0] * phases[1]);
                moments[leg] *= phases[leg] * phases[leg];
            }

            // Rotating two legs by opposite angles preserves their product.
            // Maximize Re(exp(2i angle) * (m_a + conjugate(m_b))) per pair
            // to minimize their combined normalized imaginary energy.
            for (int step = 0; step < 24; step++)
            {
                int a = step % 3, b = (a + 1) % 3;
                Complex z = moments[a] + Complex.Conjugate(moments[b]);
                Complex phase = Complex.FromPolarCoordinates(1, -.5 * z.Phase);
                phases[a] *= phase;
                phases[b] *= Complex.Conjugate(phase);
                moments[a] *= phase * phase;
                moments[b] *= Complex.Conjugate(phase * phase);
            }
            phases[2] = Complex.One / (phases[0] * phases[1]);
            for (int j = 0; j < 48; j++)
                x[t + j] *= phases[j / 16];
        }
    }
}
