using System.Numerics;
using System.Text;
using System.Text.Json;

internal static class Tests
{
    internal static int Run()
    {
        static void Check(bool ok)
        {
            if (!ok)
                throw new InvalidOperationException("Self-test failed");
        }
        Check(Program.Decode(double.Epsilon) == (1L, -1074));
        Check(Program.Decode(-0.0) == (0L, 0));
        Check(Program.Decode(-1.5) == (-3L, -1));
        Check(Program.Decode(double.MaxValue) == ((1L << 53) - 1, 971));

        // Place one product from each family at (1,6,8), a target one.
        static double[][] Rows(int count, double value)
        {
            var rows = Enumerable.Range(0, count).Select(_ => new double[16]).ToArray();
            rows[^3][1] = rows[^2][6] = rows[^1][8] = value;
            return rows;
        }
        string json = JsonSerializer.Serialize(new
        {
            X = Rows(99, 0.5),
            Y = Rows(99, 1),
            W = Rows(99, 1.5),
            M = Rows(27, 2),
            D = Rows(27, 2.5),
            S = Rows(15, 3)
        });
        var m = Program.Read(Encoding.UTF8.GetBytes(json));
        var c = Program.Expand(m);
        // (1+2t+3t²)^3 + t(4+5t)^3 + t²(6³-8)
        Check(m.Bits == 1);
        Check(c.Select(v => v[360]).SequenceEqual(new BigInteger[] { 1, 70, 469, 344, 188, 54, 27 }));
        Check(c[2].Count(v => v == -8) == 63);
        Check(c.Where((_, p) => p != 2).All(v => v.Count(x => !x.IsZero) == 1));
        Program.Finite(m, c, 3);
        Console.WriteLine("Passed binary64 decoding, seven coefficients, target and finite evaluation.");

        foreach (string invalid in new[] { "[", "null", "{}", "{\"X\":[]," + json[1..], "{\"X\":[]}",
            json.Replace("0.5", "1e999"), json.Replace("0.5", "null"), json.Replace("0.5", "0,0") })
        {
            try
            { Program.Read(Encoding.UTF8.GetBytes(invalid)); }
            catch (Exception e) when (e is JsonException or InvalidDataException) { continue; }
            throw new InvalidOperationException("Accepted malformed input");
        }
        Console.WriteLine("Rejected eight malformed inputs.");
        return 0;
    }
}
