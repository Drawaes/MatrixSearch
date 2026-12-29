using System.Buffers.Binary;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    // Starting at parameter 1, add (s^-1 - 1)*minus/4 and
    // (s - 1)*plus/4. This leaves all first legs fixed.
    private static readonly (int Index, int Minus, int Plus)[] LaurentTerms = [
        (176,0,-8),(177,0,8),(178,0,8),(188,0,-4),(189,0,4),(190,0,4),
        (257,0,-4),(325,4,0),(333,-4,0),(420,2,0),(421,-2,0),(423,2,0),
        (428,-2,0),(429,2,0),(431,-2,0),(449,0,-4),(453,0,-4),(457,0,-4),
        (468,-4,0),(470,4,0),(471,4,0),(509,0,4),(517,-4,0),(525,4,0),
        (553,0,-4),(593,0,4),(601,0,-4),(605,0,4),(612,4,0),(613,-4,0),
        (615,4,0),(620,-4,0),(621,4,0),(623,-4,0),(662,4,0),(704,0,8),
        (705,0,-8),(706,0,-8),(716,0,4),(717,0,-4),(718,0,-4),(1136,0,8),
        (1148,0,4),(1184,0,8),(1196,0,4),(1265,0,4),(1317,0,4),(1334,4,0),
        (1380,4,0),(1382,-4,0),(1383,-4,0),(1465,0,4),(1616,0,4),(1628,0,2),
        (1801,0,-4),(1844,2,0),(1846,4,0),(1857,0,4),(1858,0,4),(1869,0,2),
        (1870,0,2),(1889,0,4),(1897,0,4),(1908,4,0),(1910,-4,0),(1911,-4,0),
        (1937,0,-4),(1945,0,4),(1956,4,0),(1957,-4,0),(1959,4,0),(1964,-4,0),
        (1965,4,0),(1967,-4,0),(1985,0,-4),(2044,-2,0),(2046,-4,0),(2049,0,4),
        (2050,0,4),(2061,0,2),(2062,0,2),(2192,0,-8),(2193,0,8),(2194,0,8),
        (2204,0,-4),(2205,0,4),(2206,0,4)
    ];
    private static readonly (int Num, int Den)[] LaurentParameters = (
        from a in Enumerable.Range(-16, 33)
        from b in Enumerable.Range(1, 16)
        where a != 0 && a != b && Math.Abs(a) <= 4 * b && b <= 4 * Math.Abs(a) && Scale % (4 * a * b) == 0 &&
            System.Numerics.BigInteger.GreatestCommonDivisor(a, b) == 1
        select (a, b)).ToArray();
    private static int[] LaurentPoint(int numerator, int denominator)
    {
        if (numerator == 0 || denominator <= 0 || Scale % (4 * numerator * denominator) != 0)
            throw new ArgumentException("Parameter outside exact grid");
        int[] f = Array.ConvertAll(CoreFixture.Value.Full, v => v * (Scale / 4));
        foreach (var (i, m, q) in LaurentTerms)
        {
            f[i] += m * (denominator - numerator) * (Scale / (4 * numerator)) +
                q * (numerator - denominator) * (Scale / (4 * denominator));
        }
        return f;
    }
    // Independently checked rational specializations of fixed-leg curves.
    // Each coefficient is a signed integer in units of 1/Scale.
    private static readonly Lazy<int[][]> ChartBank = new(() => SolverTables.ReadBrotli(
        "RankChartPoints.br", "00AF539A8C7C92995914616DAE52F0BA802DF61B6D7CC9DA6E474C54284509A7", stream =>
        {
            Span<byte> header = stackalloc byte[4];
            stream.ReadExactly(header);
            int count = BinaryPrimitives.ReadInt32LittleEndian(header);
            if (count != 864)
                throw new InvalidDataException("Chart grid length");
            int[][] points = new int[count][];
            for (int j = 0; j < count; j++)
            {
                int[] point = points[j] = new int[2304];
                stream.ReadExactly(MemoryMarshal.AsBytes(point.AsSpan()));
                if (!BitConverter.IsLittleEndian)
                    BinaryPrimitives.ReverseEndianness(point, point);
                if (!ValidArchivedCurve(point))
                    throw new InvalidDataException("Invalid chart point");
            }
            return points;
        }));

    private static void TestLaurent()
    {
        if (LaurentParameters.Length < 10 || LaurentTerms.Length != 87)
            throw new Exception("Laurent support");
        foreach (var (a, b) in LaurentParameters)
            if (!ValidArchivedCurve(LaurentPoint(a, b)))
                throw new Exception("Invalid Laurent endpoint");
        var charts = ChartBank.Value;
        if (charts.Select(StateHash).Distinct().Count() != charts.Length)
            throw new Exception("Repeated chart point");
        var negative = charts[^1].ToArray();
        negative[1]++;
        if (ValidArchivedCurve(negative))
            throw new Exception("Corrupt chart");
        Console.WriteLine($"Verified {charts.Length} distinct rational chart points and a corruption.");
        var broken = LaurentPoint(2, 1);
        broken[0]++;
        if (ValidArchivedCurve(broken))
            throw new Exception("Corrupt Laurent endpoint");
        Console.WriteLine($"Verified {LaurentParameters.Length} exact rational rank-48 parameters and a corruption.");
    }
}
