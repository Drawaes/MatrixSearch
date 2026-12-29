#:property PublishAot=false
#:project MatrixMath/MatrixMath.csproj
using System.Numerics;
using MatrixMath;

if (args is not ([] or ["--gpu"])) throw new ArgumentException("Expected --gpu or no arguments");
static void Check(bool ok, string message)
{
    if (!ok)
        throw new InvalidDataException(message);
}

Rational half = new(-6, -12);
BigInteger large = BigInteger.Pow(10, 100);
Check(default(Rational) == 0 && half == Rational.Parse("1/2"), "Rational normalization");
Check(new Rational(large + 1, large) * large - large == 1, "Large coefficients");
try
{
    _ = half / 0;
    throw new InvalidOperationException("Zero denominator accepted");
}
catch (DivideByZeroException) { }

var product = new Laurent((-1, half), (1, 1)) * new Laurent((-1, 1), (1, -2));
Check(product.Support.SequenceEqual([-2, 2]) && product[-2] == half && product[2] == -2, "Laurent product");
Check(!(product + new Laurent((-2, -half), (2, 2))).Support.Any(), "Laurent cancellation");

Elimination matrix = new();
Check(matrix.Insert(new Sparse { [2] = 2, [5] = 4 }, 0) is null, "First pivot");
Check(matrix.Insert(new Sparse { [5] = 1 }, 1) is null, "Second pivot");
var kernel = matrix.Insert(new Sparse { [2] = 1 }, 2)!;
Check(matrix.Rank == 2 && kernel[0] == -half && kernel[1] == 2 && kernel[2] == 1, "Kernel");
var (rem, weights) = matrix.Reduce(new Sparse { [2] = 1, [4] = 1 });
Check(rem.Count == 1 && rem[4] == 1 && weights[0] == -half && weights[1] == 2, "Obstruction");

int[] schoolbook = new int[64 * 48];
for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++)
        {
            int t = 48 * (16 * i + 4 * j + k);
            schoolbook[t + 4 * i + j] = 1;
            schoolbook[t + 16 + 4 * j + k] = 1;
            schoolbook[t + 32 + 4 * k + i] = 1;
        }
Check(Tensor.Residual(Array.ConvertAll(schoolbook, v => (double)v)).All(v => v == 0), "Real residual");
Random rng = new(47);
foreach (int p in new[] { 2, 3, 5, 7, 11, 13, 101, 127 })
{
    PrimeField field = new(p);
    Check(Tensor.Defect(schoolbook, field).All(v => v == 0), "Field identity");
    Check(Tensor.Defect(schoolbook[48..], field).Count(v => v != 0) == 1, "Deleted product");
    for (int n = 0; n <= 2 * Vector<int>.Count + 3; n++)
    {
        int[] a = Enumerable.Range(0, n).Select(_ => rng.Next(p)).ToArray();
        int[] b = Enumerable.Range(0, n).Select(_ => rng.Next(p)).ToArray();
        for (int k = -p; k < p; k++)
        {
            int[] x = [.. a];
            field.AddMultiple(x, b, k);
            Check(x.Select((v, i) => v == field.Reduce(a[i] + k * b[i])).All(t => t), "Vector update");
            field.AddMultiple(x, x, -1);
            Check(x.All(v => v == 0), "Aliased row");
        }
    }

    const int cols = 17, sides = 3;
    int[] truth = Enumerable.Range(0, cols * sides).Select(_ => rng.Next(p)).ToArray();
    int[][] rows = Enumerable.Range(0, 2 * cols).Select(i =>
    {
        int[] row = new int[cols + sides];
        for (int j = 0; j < cols; j++)
            row[j] = i >= cols ? rng.Next(p) : i == j ? 1 : 0;
        for (int s = 0; s < sides; s++)
            for (int j = 0; j < cols; j++)
                row[cols + s] = (row[cols + s] + row[j] * truth[s * cols + j]) % p;
        return row;
    }).ToArray();
    var solved = FieldSolver.Solve(field, rows, cols, rng);
    Check(solved.Errors == 0 && solved.Delta.SequenceEqual(truth), "Planted linear systems");
    int[] changed = [.. truth];
    changed[cols] = (changed[cols] + 1) % p;
    Check(FieldSolver.Score(field, rows, cols, changed).SequenceEqual([0, rows.Count(row => row[0] != 0), 0]),
        "Only the perturbed side has residuals");
    int[] inconsistent = new int[cols + sides];
    inconsistent[^1] = 1;
    Check(FieldSolver.Solve(field, [.. rows, inconsistent], cols, rng).Errors == 1, "Inconsistent row");
    if (p is 7 or 11 or 13)
        Check(FieldSolver.Shortlist(field, [inconsistent], cols, 128, rng).Count == 0, "No editable coefficients");
    if (args.Length == 1 && p is 7 or 11 or 13)
    {
        var best = FieldSolver.Shortlist(field, rows, cols, 128, rng).First();
        Check(best.Errors == 0 && best.Delta.SequenceEqual(truth), $"CUDA solve over F{p}");
        // A single variable over F7 forces duplicates even before the eight-result limit.
        if (p == 7)
        {
            var repeated = FieldSolver.Shortlist(field, [[1, 0]], 1, 128, new Random(47));
            Check(repeated.Count is >= 1 and <= 7 && repeated[0].Errors == 0 &&
                repeated.Select(x => x.Delta[0]).Distinct().Count() == repeated.Count,
                "Duplicate CUDA trials return each delta once");
        }
    }
}
Console.WriteLine("Exact arithmetic, elimination, tensor residuals and eight prime fields passed." +
    (args.Length == 1 ? " CUDA passed over 7, 11 and 13." : ""));
