#:property PublishAot=false
#:project ../MatrixMath/MatrixMath.csproj
using System.Text.Json;
using MatrixMath;

static JsonElement Load(string path) => JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(path));
static double Norm(ReadOnlySpan<double> v)
{
    double s = 0;
    foreach (var x in v)
        s += x * x;
    return Math.Sqrt(s);
}
static double Weight(double[] x) => Norm(x.AsSpan(0, 16)) * Norm(x.AsSpan(16, 16)) * Norm(x.AsSpan(32, 16));
static double[] Balance(double[] x, double weight = 1)
{
    double w = Math.Cbrt(Weight(x) * weight);
    if (!(w > 0))
        throw new InvalidDataException("Empty factor");
    for (int i = 0; i < 48; i += 16)
    {
        var leg = x.AsSpan(i, 16);
        double scale = w / Norm(leg);
        for (int j = 0; j < 16; j++)
            leg[j] *= scale;
    }
    return x;
}

var family = Load("proofs/Family48/PencilFamily.json");
var a = family.GetProperty("Products").EnumerateArray().Select(term =>
    Balance(term.GetProperty("Coefficients").Deserialize<double[]>()!, 1.0 / family.GetProperty("Denominator").GetInt32())).ToList();
// At b=1 powers disappear. Break exact ties by term order before rounding cube roots.
int drop = a.FindIndex(x => Weight(x) <= a.Min(Weight) * (1 + 1e-13));
double omitted = Weight(a[drop]) / 8;
a.RemoveAt(drop);
var data = Load("tools/Rank47/Corrections/reduced.json").Deserialize<Dictionary<string, double[][]>>()!;
const double t = 1.0 / 16;
List<double[]> b = [];
foreach (var (keys, scale) in new[] { ("XYW", 1 / (t * t)), ("MD", 1 / t), ("S", 1.0) })
{
    var groups = keys.Select(c => data[c.ToString()]).ToArray();
    for (int i = 0; i < groups[0].Length; i += 3)
    {
        double[] term = new double[48];
        for (int j = 0; j < 48; j++)
            foreach (var rows in groups.Reverse())
                term[j] = t * term[j] + rows[i + j / 16][j % 16];
        b.Add(Balance(term, scale));
    }
}
var lab = Load("tools/Rank47/Lab/curve/trial-4096.json");
var c = lab.GetProperty("corrected").Deserialize<double[]>()!.Chunk(48).Select(x => Balance(x));
double[][] anchors = [.. new[] { a.AsEnumerable(), b, c }.Select(rows => rows.SelectMany(x => x).ToArray())];
if (anchors.Any(x => x.Length != 47 * 48)) throw new InvalidDataException("Expected 47 products");

// Homogeneous coordinates give ten cubic monomials. Subtract (u+v+w)^3 T.
int[] indices = [0, 1, 2];
var triples = (from i in indices from j in indices from k in indices select (i, j, k)).ToArray();
var basis = triples.Where(e => e.i <= e.j && e.j <= e.k).ToArray();
var coeff = basis.Select(_ => new double[4096]).ToArray();
foreach (var (i, j, k) in triples)
{
    int low = Math.Min(i, Math.Min(j, k)), high = Math.Max(i, Math.Max(j, k));
    var row = coeff[Array.IndexOf(basis, (low, i + j + k - low - high, high))];
    foreach (int h in Tensor.Target)
        row[h]--;
    for (int r = 0; r < 47 * 48; r += 48)
        Tensor.Add(row, anchors[i].AsSpan(r), anchors[j].AsSpan(r + 16), anchors[k].AsSpan(r + 32));
}
var gram = coeff.Select(x => coeff.Select(y => x.Zip(y, (u, v) => u * v).Sum() / 64).ToArray()).ToArray();
static void Check(double x, double expected)
{
    if (!double.IsFinite(x) || Math.Abs(x - expected) > 1e-10 * Math.Max(1, Math.Abs(expected)))
        throw new InvalidDataException($"Mismatch {x:R} vs {expected:R}");
}
Check(Math.Sqrt(gram[0][0]), omitted);
Check(Math.Sqrt(gram[9][9]), lab.GetProperty("error").GetDouble());
foreach (var (u, v) in new[] { (.23, .15), (.52, .34), (-.11, .96) })
{
    double[] weights = [u, v, 1 - u - v];
    double[] mix = Enumerable.Range(0, 47 * 48).Select(h => indices.Sum(i => weights[i] * anchors[i][h])).ToArray();
    var m = basis.Select(e => weights[e.i] * weights[e.j] * weights[e.k]).ToArray();
    double score = gram.Select((row, i) => m[i] * row.Select((x, j) => m[j] * x).Sum()).Sum();
    Check(score, Math.Pow(Norm(Tensor.Residual(mix)) / 8, 2));
}
const string path = "docs/landscape.html", marker = "const gram = ";
string page = File.ReadAllText(path);
int index = page.IndexOf(marker, StringComparison.Ordinal);
if (index < 0) throw new InvalidDataException("Missing Gram matrix");
int start = index + marker.Length, end = page.IndexOf(';', start);
if (args is ["--write"])
    File.WriteAllText(path, page[..start] + JsonSerializer.Serialize(gram) + page[end..]);
else
{
    if (args.Length != 0)
        throw new ArgumentException("Expected --write or no arguments");
    var stored = JsonSerializer.Deserialize<double[][]>(page[start..end])!;
    if (stored.Length != 10 || stored.Any(row => row.Length != 10))
        throw new InvalidDataException("Invalid matrix size");
    for (int i = 0; i < 10; i++)
    for (int j = 0; j < 10; j++)
        Check(gram[i][j], stored[i][j]);
}
Console.WriteLine($"Omitted term {drop + 1}. Relative errors {Math.Sqrt(gram[0][0]):G9}, {Math.Sqrt(gram[6][6]):G9}, {Math.Sqrt(gram[9][9]):G9}");
