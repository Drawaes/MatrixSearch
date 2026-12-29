#:property PublishAot=false
using System.Text.Json;

const string gpu = "results/discovery-audit/Gpu/";
string[] runs = ["confirm", "extra-9422", "extra-9423"];
int states = 0;
var log = new List<JsonElement>();
foreach (var run in runs)
{
    var path = gpu + run;
    log.AddRange(File.ReadLines(path + "/run.jsonl").Select(x => JsonSerializer.Deserialize<JsonElement>(x)));
    foreach (var file in Directory.EnumerateFiles(path, "search-*.json"))
    {
        using var j = JsonDocument.Parse(File.ReadAllText(file));
        var obj = j.RootElement;
        int p = obj.GetProperty("p").GetInt32(), r = obj.GetProperty("r").GetInt32();
        var scores = obj.GetProperty("final").Deserialize<int[]>()!;
        var parents = obj.GetProperty("parents").Deserialize<int[][]>()!;
        if (scores.Length != parents.Length)
            throw new Exception(file);
        for (int i = 0; i < parents.Length; i++)
        {
            var v = parents[i];
            if (v.Length != r * 48 || v.Any(t => t < 0 || t >= p))
                throw new Exception("Range");
            int e = Residual(v, p).Count(t => t != 0);
            if (scores[i] / 32 != e || scores[i] % 32 != Defect(v, p))
                throw new Exception(file);
            states++;
        }
    }
}
var walks = log.Where(t => t.TryGetProperty("route", out _)).ToArray();
var scoresLog = log.Where(t => t.TryGetProperty("tested", out _)).ToArray();
long Sum(string key, JsonElement[] rows) => rows.Sum(t => t.GetProperty(key).GetInt64());
if (walks.Length != 132 || scoresLog.Length != 36 || Sum("solutions", scoresLog) != 0) throw new Exception("Unexpected run count or solution");
var input = File.ReadAllText("tools/Discovery/Sat/F3Two.txt").Trim().Select(c => c - '0').ToArray();
var residual = Residual(input, 3);
var wrong = residual.Select((v, i) => new { a = i / 256, b = i / 16 % 16, c = i % 16, value = v }).Where(t => t.value != 0).ToArray();
if (wrong.Length != 2) throw new Exception("Fixture error");
int[] restored = new int[48 * 48];
input.CopyTo(restored, 0);
restored[2256] = restored[2272] = restored[2288] = restored[2289] = 1;
if (Residual(restored, 3).Any(v => v != 0)) throw new Exception("Missing-product check");
// The residual has magnitude at most 49 on signed inputs.
int signedErrors = Residual(restored.Select(v => v == 2 ? -1 : v).ToArray(), 101).Count(t => t != 0);
var refined = new List<object>();
foreach (int rank in new[] { 47, 46 })
foreach (int group in new[] { 2, 3 })
{
    using var j = JsonDocument.Parse(File.ReadAllText($"{gpu}long-cross/best-{rank}-1-{group}.json"));
    var v = j.RootElement.GetProperty("factors").Deserialize<decimal[]>()!;
    if (v.Length != rank * 48)
        throw new Exception("Shape");
    decimal loss = 0;
    for (int a = 0; a < 16; a++)
    for (int b = 0; b < 16; b++)
    for (int c = 0; c < 16; c++)
    {
        decimal e = a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4 ? 1 : 0;
        for (int t = 0; t < v.Length; t += 48)
            e -= v[t + a] * v[t + 16 + b] * v[t + 32 + c];
        loss += e * e;
    }
    if (Math.Abs((double)loss - j.RootElement.GetProperty("loss").GetDouble()) > 1e-10)
        throw new Exception("Decimal replay");
    double[] norms = v.Chunk(48).Select(term => Math.Sqrt(term.Chunk(16)
        .Select(leg => leg.Sum(x => (double)(x * x))).Aggregate(1d, (a, b) => a * b))).ToArray();
    refined.Add(new { rank, group, loss, relativePercent = Math.Sqrt((double)loss) * 12.5, peak = norms.Max(), normRatio = norms.Sum() / 8 });
}
var delta = Enumerable.Range(0, 3).Select(axis =>
{
    var y = new int[input.Length];
    for (int i = 0; i < y.Length; i++)
        y[i] = input[48 * (i / 48) + (i % 48 + 16 * axis) % 48];
    return Defect(y, 3);
}).ToArray();
var result = new
{
    states,
    walks = Sum("count", walks),
    flips = Sum("flips", walks),
    splits = Sum("plus", walks),
    merges = Sum("merges", walks),
    sampledChecks = Sum("checkedCount", walks),
    proposals = Sum("tested", scoresLog),
    wrong,
    delta,
    signedErrors,
    refined
};
string summary = JsonSerializer.Serialize(result, new JsonSerializerOptions { WriteIndented = true });
File.WriteAllText(gpu + "replay.json", summary);
Console.WriteLine(summary);

// Accumulate one independent outer product at a time.
static int[] Residual(int[] x, int p)
{
    var result = new int[4096];
    for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    for (int k = 0; k < 4; k++)
        result[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;
    for (int t = 0; t < x.Length; t += 48)
        for (int a = 0; a < 16; a++)
        if (x[t + a] != 0)
            for (int b = 0; b < 16; b++)
            if (x[t + 16 + b] != 0)
                for (int c = 0; c < 16; c++)
                    result[256 * a + 16 * b + c] -= x[t + a] * x[t + 16 + b] * x[t + 32 + c];
    return result.Select(v => (v % p + p) % p).ToArray();
}

// Insert whole columns into a 256-dimensional basis, then the target slices.
static int Defect(int[] x, int p)
{
    var columns = new int[256][];
    bool Add(int[] v)
    {
        for (int i = 0; i < 256; i++)
        {
            int a = v[i] % p;
            if (a == 0)
                continue;
            if (columns[i] is { } col)
            {
                for (int j = i; j < 256; j++)
                    v[j] = (v[j] + (p - a) * col[j]) % p;
            }
            else
            {
                int b = 1;
                while (a * b % p != 1)
                    b++;
                for (int j = i; j < 256; j++)
                    v[j] = v[j] * b % p;
                columns[i] = v;
                return true;
            }
        }
        return false;
    }
    for (int t = 0; t < x.Length; t += 48)
    {
        var v = new int[256];
        for (int i = 0; i < 256; i++)
            v[i] = x[t + 16 + i / 16] * x[t + 32 + i % 16] % p;
        Add(v);
    }
    int delta = 0;
    for (int a = 0; a < 16; a++)
    {
        var v = new int[256];
        for (int k = 0; k < 4; k++)
            v[16 * (4 * (a % 4) + k) + 4 * k + a / 4] = 1;
        if (Add(v))
            delta++;
    }
    return delta;
}
