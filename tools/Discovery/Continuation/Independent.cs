using System.Numerics;

internal static class Independent
{
    internal static void CheckError(double[] factors, double reported)
    {
        decimal[] x = Array.ConvertAll(factors, v => (decimal)v);
        decimal loss = 0;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
                for (int k = 0; k < 16; k++)
                {
                    decimal residual = a % 4 == b / 4 && k / 4 == a / 4 && k % 4 == b % 4 ? -1 : 0;
                    for (int j = 0; j < x.Length; j += 48)
                        residual += x[j + a] * x[j + 16 + b] * x[j + 32 + 4 * (k % 4) + k / 4];
                    loss += residual * residual;
                }
        double error = Math.Sqrt((double)loss) / 8;
        if (Math.Abs(error - reported) > 1e-10)
            throw new InvalidDataException("Numerical error mismatch");
        Console.WriteLine($"Decimal check, {x.Length / 48} products, relative error {error:R}");
    }

    // Evaluate every pair of input matrix units. For true multiplication
    // compute the expected output directly with row-major matrix indices.
    internal static void Check(Hit h, Trial c)
    {
        var x = h.Numerators;
        if (x.Length != c.Rank * 48 || h.Denominator <= 0)
            throw new InvalidDataException();
        BigInteger cube = BigInteger.Pow(h.Denominator, 3);
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                BigInteger[] output = new BigInteger[16];
                for (int offset = 0; offset < x.Length; offset += 48)
                {
                    var product = (BigInteger)x[offset + a] * x[offset + 16 + b];
                    for (int row = 0; row < 4; row++)
                        for (int col = 0; col < 4; col++)
                            output[4 * row + col] += product * x[offset + 32 + 4 * col + row];
                }
                for (int k = 0; k < 16; k++)
                {
                    long expected = c.Family == "plant" && c.Rank < 48
                        ? c.Goal[256 * a + 16 * b + 4 * (k % 4) + k / 4]
                        : a % 4 == b / 4 && k / 4 == a / 4 && k % 4 == b % 4 ? 64 : 0;
                    if (64 * output[k] != cube * expected)
                        throw new InvalidDataException("Verification failed");
                }
            }
    }
}
