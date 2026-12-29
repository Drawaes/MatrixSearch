#:property PublishAot=false
#:project MatrixMath/MatrixMath.csproj
using System.Numerics;
using System.Text.Json;
using MatrixMath;

var supports = new Dictionary<int, SortedSet<int>>();
foreach (int width in new[] { 12, 24 })
{
    var support = supports[width] = [];
    for (int center = 1; center <= width; center++)
    {
        Laurent sum = new();
        for (int selected = 1; selected <= width; selected++)
        {
            Laurent poly = new((0, 1));
            for (int node = 1; node <= width; node++)
                if (node != selected)
                    poly *= new Laurent((0, new Rational(center - node, selected - node)), (1, new Rational(1, selected - node)));
            if (poly[0] != (center == selected ? 1 : 0))
                throw new InvalidDataException("Separator");
            support.UnionWith(poly.Support);
            sum += poly;
        }
        if (!sum.Support.SequenceEqual([0]) || sum[0] != 1)
            throw new InvalidDataException("Partition of unity");
    }
}
const int first = 138, second = 66;
int collisions = 0;
(int Count, int U, int V, int Min, int Max) best = (int.MaxValue, 0, 0, 0, 0);
int[] seen = new int[160 * (first + 2 * second) + 1];
for (int u = 1; u <= 160; u++)
    for (int v = 1; v <= 160; v++)
    {
        if (BigInteger.GreatestCommonDivisor(u, v) != 1)
            continue;
        if (v <= first && u <= second)
        { collisions++; continue; }
        int count = 0, min = 0, max = 0, stamp = 161 * u + v;
        for (int a = 0; a <= first; a++)
            for (int b = a == 0 ? 0 : -second; b <= second; b++)
            {
                int exponent = u * a + v * b;
                if (exponent == 0 && (a != 0 || b != 0))
                    throw new InvalidDataException("Collision");
                if (seen[exponent + 160 * second] == stamp)
                    continue;
                seen[exponent + 160 * second] = stamp;
                count++;
                min = Math.Min(min, exponent);
                max = Math.Max(max, exponent);
            }
        if (count < best.Count)
            best = (count, u, v, min, max);
    }
for (int degree = 1; degree <= 24; degree++)
    for (int k = 0; k <= degree; k++)
    {
        BigInteger total = 0, weight = -1;
        for (int j = 1; j <= degree + 1; j++)
        {
            weight = -weight * (degree + 2 - j) / j;
            total += weight * BigInteger.Pow(j, k);
        }
        if (total != (k == 0 ? 1 : 0))
            throw new InvalidDataException("Finite differences");
    }
var result = new
{
    one_orientation_separator_support = supports,
    first_stage_degree = first,
    second_stage_degree = second,
    separate_evaluations = (first + 1) * (second + 1),
    composition_support = "enclosure only: a=0,b=0..66; a=1..138,b=-66..66",
    enclosure_reason = "Second-stage Laurent maps on each global leg have exponents -22..22. Applying three maps to an arbitrary first-stage error gives -66..66; its constant first-stage coefficient has the second-stage polynomial support 0..66.",
    projection_weight_range = "coprime p,q in 1..160",
    rejected_weight_pairs = collisions,
    best_enclosure_projection = new[] { best.Count, best.U, best.V, best.Min, best.Max },
    rational_extraction_tests = "all monomials through degree 24, exact integer binomial weights",
    new_construction_verified = false,
    remaining_proof_obligation = "Derive the actual composed two-stage bivariate support including all coordinate maps and auxiliary copies; the enclosure cannot certify a saving. No modified costs enter family search."
};
string path = args switch
{
    [] => "results/interpolation.json",
    ["--output", var file] => file,
    _ => throw new ArgumentException("Expected --output FILE")
};
Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
File.WriteAllText(path, JsonSerializer.Serialize(result, new JsonSerializerOptions { WriteIndented = true }) + "\n");
Console.WriteLine(JsonSerializer.Serialize(result));
