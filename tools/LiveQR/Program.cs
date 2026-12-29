using System.Numerics;
using System.Text.Json;

using var source = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "RankOrbitSeeds.json")));
var known = source.RootElement.GetProperty("Sixteenths").EnumerateArray().Select(v => v.GetInt32() / 16d).ToArray();

foreach (bool complex in new[] { false, true })
{
    double[] real = known.ToArray();
    double[]? imaginary = complex ? new double[real.Length] : null;
    for (int a = 0; a < real.Length; a += 48)
    {
        // A shared-index shear by i/3 has an inverse on the missing C leg.
        if (imaginary != null)
            for (int j = 0; j < 4; j++)
                imaginary[a + j] = real[a + 4 + j] / 3;
        Array.Clear(real, a + 32, 16);
    }
    var recovered = LiveQR.Refine(real, imaginary, 0, 0);
    Check(recovered.Relative < 1e-12 && Error(recovered.Real, recovered.Imaginary) < 1e-12, "C recovery");

    foreach (int rank in new[] { 46, 47 })
    {
        double[] r = real[..(rank * 48)];
        double[]? im = imaginary?[..r.Length];
        var rng = new Random(rank);
        for (int i = 0; i < r.Length; i++)
            r[i] += 0.01 * (rng.NextDouble() - 0.5);
        double[] copy = r.ToArray();
        var session = new LiveQR.Session(r, im, 0);
        var projected = session.Advance(0);
        var first = session.Advance(64);
        Array.Clear(first.Real);
        var second = session.Advance(64);
        var whole = LiveQR.Refine(r, im, 128, 0);
        Check(r.SequenceEqual(copy), "input mutation");
        Check(second.Real.SequenceEqual(whole.Real) && second.Imaginary.SequenceEqual(whole.Imaginary), "continuation");
        Check(second.Relative < first.Relative && first.Relative < projected.Relative, "descent");
        Check(second.Imaginary.Any(v => v != 0) == complex, "field");
        Check(Math.Abs(Error(second.Real, second.Imaginary) - second.Relative) < 1e-11, "relative error");
    }
}

// A single unit design column selects one target coefficient. The ridge
// solution is 1 / (1 + ridge), with 63 other target entries left untouched.
var unit = new double[48];
unit[0] = unit[16] = 1;
var shrink = LiveQR.Refine(unit, null, 0, 3);
Check(Math.Abs(shrink.Real[32] - 0.25) < 1e-14, "ridge coefficient");
Check(Math.Abs(shrink.Relative - Math.Sqrt(63 + 0.75 * 0.75) / 8) < 1e-14, "unpenalized error");

var duplicate = known[..(47 * 48)];
Array.Copy(duplicate, 0, duplicate, 48, 48);
Reject<ArithmeticException>(() => LiveQR.Refine(duplicate, null, 0, 0));
var ridge = LiveQR.Refine(duplicate, null, 8, 1e-8);
Check(Math.Abs(Error(ridge.Real, ridge.Imaginary) - ridge.Relative) < 1e-11, "regularized solve");
Reject<ArgumentException>(() => LiveQR.Refine(known, [], 0, 0));
Reject<ArgumentException>(() => LiveQR.Refine(known[..^1], null, 0, 0));
Reject<ArgumentOutOfRangeException>(() => LiveQR.Refine(known, null, -1, 0));
Reject<ArgumentOutOfRangeException>(() => LiveQR.Refine(known, null, 1, double.NaN));
Reject<ArgumentOutOfRangeException>(() => LiveQR.Refine(known, null, 1, -1));
Reject<ArithmeticException>(() => LiveQR.Refine(new double[46 * 48], null, 1, 0));
known[32] = double.NaN;
Reject<ArgumentException>(() => LiveQR.Refine(known, null, 0, 0));
Console.WriteLine("LiveQR CPU checks passed.");

static double Error(double[] real, double[] imaginary)
{
    var v = real.Zip(imaginary, (r, i) => new Complex(r, i)).ToArray();
    double sum = 0;
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++)
            for (int k = 0; k < 16; k++)
            {
                Complex residual = i % 4 == j / 4 && k == 4 * (j % 4) + i / 4 ? -1 : 0;
                for (int a = 0; a < v.Length; a += 48)
                    residual += v[a + i] * v[a + 16 + j] * v[a + 32 + k];
                sum += residual.Magnitude * residual.Magnitude;
            }
    return Math.Sqrt(sum / 64);
}

static void Check(bool valid, string operation)
{
    if (!valid)
        throw new InvalidOperationException(operation);
}

static void Reject<T>(Action test) where T : Exception
{
    try
    { test(); }
    catch (T) { return; }
    throw new InvalidOperationException($"Expected {typeof(T).Name}");
}
