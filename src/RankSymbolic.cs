internal static partial class RankGpu
{
    // (product(C+tD)-product(C-tD))/(2t) has constant term
    // with one derivative per summand, plus t² D0 D1 D2.
    // Store rational C,D and the ordinary terms separately from finite identities.
    private const int SymbolicLimit = 1000000;
    internal readonly record struct LimitCost(int Missing, int Extra, double Squared)
    {
        internal double Energy(int d) => TargetWeight * Missing + Extra + .25 * Squared / Math.Pow(d, 6);
    }
    internal sealed record RationalLimit(int Round, int D, int[] Rest, int[] Center, int[] Direction, LimitCost Cost);
    internal sealed partial class Progress
    {
        public RationalLimit? Symbolic { get; set; }
        public long LimitAttempts { get; set; }
        public long LimitRejected { get; set; }
        public long SymbolicRefits { get; set; }
        public long SymbolicEquationWins { get; set; }
        public long SymbolicSkips { get; set; }
        public long SymbolicDry { get; set; }
        public long SymbolicWins { get; set; }
        public double PeakRatio { get; set; }
    }

    private static int[] LimitTerms(RationalLimit b)
    {
        int[] terms = new int[b.Rest.Length + 3 * Width];
        b.Rest.CopyTo(terms, 0);
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < Width; i++)
                terms[b.Rest.Length + a * Width + i] = i / 16 == a ? b.Direction[i] : b.Center[i];
        return terms;
    }

    // At most one large vector in each product. Even at d=16 the sum of
    // 65 products is bounded by 65*16^3*SymbolicLimit, safely within Int64.
    private static LimitCost ScoreLimit(RationalLimit b)
    {
        var terms = LimitTerms(b);
        long[] r = Array.ConvertAll(RequiredCells, x => (long)x * b.D * b.D * b.D);
        for (int t = 0; t < terms.Length; t += Width)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    long pair = (long)terms[t + i] * terms[t + 16 + j];
                    if (pair == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        r[256 * i + 16 * j + k] -= pair * terms[t + 32 + k];
                }
        int missing = 0, extra = 0;
        double squared = 0;
        for (int n = 0; n < r.Length; n++)
        {
            if (r[n] == 0)
                continue;
            if (RequiredCells[n] != 0)
                missing++;
            else
                extra++;
            squared += (double)r[n] * r[n];
        }
        return new(missing, extra, squared);
    }

    private static void ValidateSymbolic(Progress h, int rank)
    {
        if (h.SymbolicRefits < 0 || h.SymbolicWins < 0 || h.SymbolicWins > h.SymbolicRefits ||
            h.LimitAttempts < 0 || h.LimitRejected < 0 || h.LimitRejected > h.LimitAttempts ||
            !double.IsFinite(h.PeakRatio) || h.PeakRatio < 0)
            throw new InvalidDataException("Invalid limit statistics");
        if (h.Symbolic is not { } b)
            return;
        if (!Grids.Contains(b.D) || b.Center.Length != Width || b.Direction.Length != Width ||
            b.Rest.Length != (rank - 2) * Width || !HasProducts(b.Center) || !HasProducts(b.Rest) ||
            b.Center.Any(v => Math.Abs((long)v) > b.D) || b.Direction.Any(v => Math.Abs((long)v) > SymbolicLimit * b.D) ||
            b.Rest.Where((v, i) => Math.Abs((long)v) > (i % Width < 32 ? b.D : SymbolicLimit * b.D)).Any() ||
            ScoreLimit(b) != b.Cost)
            throw new InvalidDataException("Invalid symbolic limit");
    }

    private static void ProbeLimit(Progress h, BorderFamily family)
    {
        h.LimitAttempts++;
        double[] peak = new double[3];
        for (int i = 0; i < Width; i++)
            peak[i / 16] = Math.Max(peak[i / 16], Math.Abs(family.Center[i]));
        if (peak.Any(x => !(x > 0)) || CanonicalGridInput(family.Rest, SymbolicLimit) is not { } other)
        {
            h.LimitRejected++;
            return;
        }
        double[] c = new double[Width], delta = new double[Width];
        for (int i = 0; i < Width; i++)
        {
            c[i] = family.Center[i] / peak[i / 16];
            delta[i] = family.Direction[i] * peak[(i / 16 + 1) % 3] * peak[(i / 16 + 2) % 3];
            if (!double.IsFinite(delta[i]) || Math.Abs(delta[i]) > SymbolicLimit)
            {
                h.LimitRejected++;
                return;
            }
        }
        bool dry = h.SymbolicDry >= 32;
        bool gained = false;
        foreach (int d in Grids)
        {
            if (dry && h.LimitAttempts % 8 != 0 && d != Grids[h.LimitAttempts % Grids.Length] && d != h.Symbolic?.D)
            {
                h.SymbolicSkips++;
                continue;
            }
            RationalLimit trial = new(family.Round, d, RoundGrid(other, d), RoundGrid(c, d),
                Array.ConvertAll(delta, v => (int)Math.Round(v * d)), default);
            var cost = ScoreLimit(trial);
            var fitted = PolishLimit(trial);
            h.SymbolicRefits++;
            if (fitted.Cost.Missing + fitted.Cost.Extra < cost.Missing + cost.Extra)
            {
                h.SymbolicEquationWins++;
                gained = true;
            }
            if (fitted.Cost.Energy(d) < cost.Energy(d))
            {
                h.SymbolicWins++;
                trial = fitted;
            }
            else
                trial = trial with { Cost = cost };
            if (h.Symbolic == null || trial.Cost.Energy(d) < h.Symbolic.Cost.Energy(h.Symbolic.D))
                h.Symbolic = trial;
        }
        h.SymbolicDry = gained ? 0 : h.SymbolicDry + 1;
    }

    // With the center fixed, the three derivative vectors and the W vectors
    // of ordinary terms form a single linear model for the constant coefficient.
    // Refit them together against an exact integer residual, keeping poles paired.
    private static RationalLimit PolishLimit(RationalLimit b)
    {
        int[] terms = LimitTerms(b);
        long[] r = Array.ConvertAll(RequiredCells, x => (long)x * b.D * b.D * b.D);
        for (int t = 0; t < terms.Length; t += Width)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    long w = (long)terms[t + i] * terms[t + 16 + j];
                    if (w != 0)
                        for (int k = 0; k < 16; k++)
                            r[256 * i + 16 * j + k] -= w * terms[t + 32 + k];
                }
        int bound = SymbolicLimit * b.D;
        for (int sweep = 0; sweep < 3; sweep++)
            for (int t = terms.Length - Width; t >= 0; t -= Width)
            {
                int leg = t >= b.Rest.Length ? (t - b.Rest.Length) / Width : 2;
                int a = t + 16 * ((leg + 1) % 3), c = t + 16 * ((leg + 2) % 3);
                for (int k = 0; k < 16; k++)
                {
                    int site = t + 16 * leg + k;
                    long dot = 0, norm = 0;
                    for (int i = 0; i < 16; i++)
                        for (int j = 0; j < 16; j++)
                        {
                            int w = terms[a + i] * terms[c + j], cell = SliceIndex(leg, k, i, j);
                            dot += r[cell] * w * CellWeight(cell);
                            norm += (long)w * w * CellWeight(cell);
                        }
                    if (norm == 0)
                        continue;
                    int next = (int)Math.Clamp(terms[site] + Math.Round((double)dot / norm), -bound, bound);
                    int delta = next - terms[site];
                    if (delta == 0)
                        continue;
                    terms[site] = next;
                    for (int i = 0; i < 16; i++)
                        for (int j = 0; j < 16; j++)
                            r[SliceIndex(leg, k, i, j)] -= (long)delta * terms[a + i] * terms[c + j];
                }
            }
        int[] direction = new int[Width];
        for (int l = 0; l < 3; l++)
            Array.Copy(terms, b.Rest.Length + l * Width + 16 * l, direction, 16 * l, 16);
        var fitted = b with { Rest = terms[..b.Rest.Length], Direction = direction };
        if (!HasProducts(fitted.Rest))
            fitted = b;
        return fitted with { Cost = ScoreLimit(fitted) };
    }
}
