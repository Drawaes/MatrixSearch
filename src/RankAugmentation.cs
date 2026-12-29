internal static partial class RankGpu
{
    private const int AugmentMode = 8;

    // Hold two unit vectors fixed and solve for the remaining factor of one residual product.
    private static double ContractResidual(ReadOnlySpan<double> residual, Span<double> term, int leg)
    {
        Span<double> result = term.Slice(16 * leg, 16);
        result.Clear();
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                int offset = (i * 16 + j) * 16;
                if (leg == 2)
                {
                    double weight = term[i] * term[16 + j];
                    for (int k = 0; k < 16; k++)
                        result[k] += weight * residual[offset + k];
                }
                else
                {
                    double dot = 0;
                    for (int k = 0; k < 16; k++)
                        dot += term[32 + k] * residual[offset + k];
                    if (leg == 0)
                        result[i] += dot * term[16 + j];
                    else
                        result[j] += dot * term[i];
                }
            }
        double norm = 0;
        foreach (double entry in result)
            norm += entry * entry;
        norm = Math.Sqrt(norm);
        if (norm > 0)
            for (int i = 0; i < 16; i++)
                result[i] /= norm;
        return norm;
    }

    private static double[]? Augment(Candidate seed)
    {
        double[] residual = new double[4096];
        Loss(seed.Factors, residual);
        double[] factors = new double[seed.Factors.Length + Width];
        seed.Factors.CopyTo(factors, 0);
        return FitProduct(residual, factors.AsSpan(seed.Factors.Length)) ? factors : null;
    }

    private static bool FitProduct(ReadOnlySpan<double> residual, Span<double> product)
    {
        int pivot = 0;
        for (int i = 1; i < residual.Length; i++)
            if (Math.Abs(residual[i]) > Math.Abs(residual[pivot]))
                pivot = i;
        if (Math.Abs(residual[pivot]) < 1e-14)
            return false;
        product.Clear();
        product[16 + pivot / 16 % 16] = product[32 + pivot % 16] = 1;
        double scale = 0;
        for (int iteration = 0; iteration < 8; iteration++)
            for (int leg = 0; leg < 3; leg++)
            {
                scale = ContractResidual(residual, product, leg);
                if (!(scale > 0 && double.IsFinite(scale)))
                    return false;
            }
        // Put the projection coefficient into the three unit factors in equal proportions.
        double balance = Math.Cbrt(scale);
        for (int i = 0; i < Width; i++)
            product[i] *= balance;
        return true;
    }

}
