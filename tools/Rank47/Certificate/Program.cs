using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;

internal static class Program
{
    const int Size = 16 * 16 * 16;

    static int Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args is ["--self-test"])
            return Tests.Run();
        if (args.Length == 0 || args is ["--help"])
        {
            Console.WriteLine("Certificate <file.json> [more.json ...] | --self-test");
            return args.Length == 0 ? 2 : 0;
        }

        int status = 0;
        foreach (string path in args)
        {
            try
            {
                byte[] bytes = File.ReadAllBytes(path);
                var model = Read(bytes);
                Console.WriteLine($"{path} SHA256={Convert.ToHexString(SHA256.HashData(bytes))}");
                if (!Replay(model))
                    status = Math.Max(status, 1);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException
                                             or InvalidDataException or ArgumentException or NotSupportedException)
            {
                Console.Error.WriteLine($"{path}  {ex.Message}");
                status = 2;
            }
        }
        return status;
    }

    // Each row entry is an integer divided by 2^Bits. Each tensor entry
    // therefore has the same denominator 2^(3*Bits), including target ones.
    internal record Model(int Bits, BigInteger[][] X, BigInteger[][] Y, BigInteger[][] W,
        BigInteger[][] M, BigInteger[][] D, BigInteger[][] S);

    internal static (long Mantissa, int Exponent) Decode(double value)
    {
        if (value == 0)
            return (0, 0);
        ulong bits = BitConverter.DoubleToUInt64Bits(value);
        int field = (int)(bits >> 52) & 2047;
        ulong significand = bits & ((1UL << 52) - 1);
        if (field != 0)
            significand |= 1UL << 52;
        int zeros = BitOperations.TrailingZeroCount(significand);
        long odd = (long)(significand >> zeros);
        return (value < 0 ? -odd : odd, Math.Max(1, field) - 1075 + zeros);
    }

    internal static Model Read(byte[] bytes)
    {
        using var doc = JsonDocument.Parse(bytes, new JsonDocumentOptions { AllowDuplicateProperties = false });
        var root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("Expected an object");
        int bits = 0;
        var arrays = new Dictionary<string, double[][]>();
        foreach ((string name, int count) in new[] { ("X", 99), ("Y", 99), ("W", 99), ("M", 27), ("D", 27), ("S", 15) })
        {
            if (!root.TryGetProperty(name, out var rows) || rows.ValueKind != JsonValueKind.Array ||
                rows.GetArrayLength() != count)
                throw new InvalidDataException($"Expected {count} rows in {name}");
            var array = arrays[name] = new double[count][];
            for (int i = 0; i < count; i++)
            {
                var row = rows[i];
                if (row.ValueKind != JsonValueKind.Array || row.GetArrayLength() != 16)
                    throw new InvalidDataException($"Expected 16 entries in {name}[{i}]");
                array[i] = new double[16];
                for (int j = 0; j < 16; j++)
                {
                    if (row[j].ValueKind != JsonValueKind.Number || !row[j].TryGetDouble(out double v) ||
                        !double.IsFinite(v))
                        throw new InvalidDataException($"Invalid number in {name}[{i}][{j}]");
                    bits = Math.Max(bits, -Decode(v).Exponent);
                    array[i][j] = v;
                }
            }
        }
        BigInteger Scale(double v)
        {
            var (m, e) = Decode(v);
            return (BigInteger)m << (bits + e);
        }
        BigInteger[][] Rows(string key) => arrays[key].Select(row => row.Select(Scale).ToArray()).ToArray();
        return new(bits, Rows("X"), Rows("Y"), Rows("W"), Rows("M"), Rows("D"), Rows("S"));
    }

    internal static BigInteger[][] Expand(Model m)
    {
        // Slot d stores the coefficient of t^(d-2) in the residual.
        var c = Enumerable.Range(0, 7).Select(_ => new BigInteger[Size]).ToArray();
        Add(0, m.X, m.Y, m.W);
        Add(1, m.M, m.D);
        Add(2, m.S);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    c[2][256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] -= BigInteger.One << (3 * m.Bits);
        return c;

        void Add(int offset, params BigInteger[][][] factors)
        {
            for (int r = 0; r < factors[0].Length; r += 3)
                for (int a = 0; a < factors.Length; a++)
                    for (int b = 0; b < factors.Length; b++)
                        for (int d = 0; d < factors.Length; d++)
                        {
                            var dest = c[offset + a + b + d];
                            var z = factors[d][r + 2];
                            if (Array.TrueForAll(z, v => v.IsZero))
                                continue;
                            for (int i = 0; i < 16; i++)
                                for (int j = 0; j < 16; j++)
                                {
                                    var xy = factors[a][r][i] * factors[b][r + 1][j];
                                    if (xy.IsZero)
                                        continue;
                                    for (int k = 0; k < 16; k++)
                                        dest[256 * i + 16 * j + k] += xy * z[k];
                                }
                        }
        }
    }

    // At t=2^-k the three weighted families need 4k, 2k and 0
    // additional denominator bits. Evaluate the 47 products directly.
    internal static BigInteger[] Finite(Model m, BigInteger[][] c, int k)
    {
        var rows = new List<BigInteger[]>();
        for (int r = 0; r < 99; r++)
            rows.Add(m.X[r].Select((x, i) => (x << (2 * k)) + (m.Y[r][i] << k) + m.W[r][i]).ToArray());
        for (int r = 0; r < 27; r++)
            rows.Add(m.M[r].Select((x, i) => ((x << k) + m.D[r][i]) << (r % 3 == 0 ? 2 * k : 0)).ToArray());
        for (int r = 0; r < 15; r++)
            rows.Add(m.S[r].Select(x => x << (r % 3 == 0 ? 4 * k : 0)).ToArray());

        var result = new BigInteger[Size];
        for (int n = 0; n < Size; n++)
        {
            int a = n / 256, b = n / 16 % 16, d = n % 16;
            if (a % 4 == b / 4 && b % 4 == d / 4 && d % 4 == a / 4)
                result[n] = -(BigInteger.One << (3 * m.Bits + 4 * k));
            for (int r = 0; r < rows.Count; r += 3)
                result[n] += rows[r][a] * rows[r + 1][b] * rows[r + 2][d];

            BigInteger sum = 0;
            for (int p = 0; p < 7; p++)
                sum += c[p][n] << ((6 - p) * k);
            if (sum != result[n])
                throw new InvalidOperationException($"Finite mismatch at {n}, k={k}");
        }
        return result;
    }

    static bool Replay(Model m)
    {
        var c = Expand(m);
        int bits = 3 * m.Bits;
        bool exact = true;
        for (int p = 0; p < 7; p++)
        {
            bool zero = Report($"t^{p - 2}", c[p], bits);
            if (p <= 2)
                exact &= zero;
        }
        Console.WriteLine($"Exact limit equals target: {exact}");
        int[] samples = [4, 8, 12, 16, 17, 18, 19, 20, 24, 28, 32];
        foreach (int k in samples)
            Report($"t=2^-{k}", Finite(m, c, k), bits + 4 * k);
        Console.WriteLine($"Direct products agree with Laurent evaluation at all {samples.Length} x {Size} entries.");
        return exact;
    }

    static bool Report(string label, BigInteger[] values, int bits)
    {
        BigInteger square = 0, max = 0;
        int count = 0, index = 0;
        for (int i = 0; i < values.Length; i++)
        {
            var v = BigInteger.Abs(values[i]);
            if (v.IsZero)
                continue;
            count++;
            square += v * v;
            if (v > max)
                (max, index) = (v, i);
        }
        // Shift by an even amount before taking the approximate square root.
        int shift = Math.Max(0, (int)square.GetBitLength() / 2 - 50);
        double norm = Math.ScaleB(Math.Sqrt((double)(square >> (2 * shift))), shift - bits);
        int trim = Math.Max(0, (int)max.GetBitLength() - 64);
        double peak = Math.ScaleB((double)(max >> trim), trim - bits);
        Console.WriteLine($"{label,-8} nonzero={count} norm={norm:G12} max={peak:G12} at ({index / 256},{index / 16 % 16},{index % 16})");
        Console.WriteLine($"         signed={values[index]}*2^-{bits} normSquared={square}*2^-{2 * bits}");
        return count == 0;
    }
}
