using System.Numerics;
using System.Text.Json;

System.Globalization.CultureInfo.CurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
if (args.Length == 0)
    throw new ArgumentException("Expected one or more stationary point JSON files.");

static void Check(string file, int bits)
{
    using var doc = JsonDocument.Parse(File.ReadAllText(file));
    var e = doc.RootElement;
    var x = e.GetProperty("corrected").Deserialize<double[]>()!;
    if (x.Length != 47 * 48 || !x.All(double.IsFinite))
        throw new InvalidDataException(file);
    // Grid -1 uses a common denominator that preserves every stored mantissa.
    int b = bits < 0 ? x.Where(a => a != 0).Max(a => 52 - Math.ILogB(a)) : bits;
    var z = x.Select(a => new BigInteger(Math.Round(Math.ScaleB(a, b)))).ToArray();
    if (bits < 0 && !z.Select(a => Math.ScaleB((double)a, -b)).SequenceEqual(x))
        throw new Exception("input conversion");
    BigInteger sq = 0, max = 0, gcd = 0;
    int nz = 0;
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++)
            for (int k = 0; k < 16; k++)
            {
                BigInteger v = (i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4) ? -(BigInteger.One << (3 * b)) : 0;
                for (int t = 0; t < 47 * 48; t += 48)
                    v += z[t + i] * z[t + 16 + j] * z[t + 32 + k];
                if (v.IsZero)
                    continue;
                nz++;
                sq += v * v;
                gcd = BigInteger.GreatestCommonDivisor(gcd, v);
                max = BigInteger.Max(max, BigInteger.Abs(v));
            }
    double error = Math.ScaleB(Math.Sqrt((double)sq), -3 * b - 3);
    if (bits < 0 && Math.Abs(error - e.GetProperty("error").GetDouble()) > 1e-14)
        throw new Exception(file);
    double Length(int i) => Math.Sqrt(x.Skip(i).Take(16).Sum(v => v * v));
    var w = Enumerable.Range(0, 47).Select(i => Length(i * 48) * Length(i * 48 + 16) * Length(i * 48 + 32)).ToArray();
    var spread = Enumerable.Range(0, 15).Max(i => (w[(3 * i)..(3 * i + 3)].Max() - w[(3 * i)..(3 * i + 3)].Min()) / w[(3 * i)..(3 * i + 3)].Average());
    if (bits < 0 && Math.Abs(w.Sum() / 8 - e.GetProperty("cap").GetDouble()) > 1e-6)
        throw new Exception("mass");
    Console.WriteLine($"{file},{bits},{b},{error:G16},{nz},{BigInteger.TrailingZeroCount(gcd)},{max.GetBitLength()},{spread:G9}");
}
Console.WriteLine("file,grid,bitsPerLeg,error,nonzero,commonTwoPowerExponent,bitsRequiredForZeroTest,originalTripleSpread");
foreach (var name in args)
{
    Check(name, -1);
    for (int i = 0; i <= 24; i++)
        Check(name, i);
}
