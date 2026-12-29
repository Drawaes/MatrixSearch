#:property PublishAot=false
using System.IO.Compression;
using System.Numerics;
using System.Text.Json;

const string root = "results/discovery-audit/";
const string output = root + "Gpu/family/obstructions.json";
using var input = JsonDocument.Parse(File.ReadAllText(root + "Segre/binary.json"));
var seeds = input.RootElement.GetProperty("seeds").Deserialize<int[][]>()!;
var logs = File.ReadLines(root + "Gpu/family/run.jsonl").Select(x => JsonSerializer.Deserialize<JsonElement>(x)).ToArray();
var reference = new int[2256];
using (var zip = ZipFile.OpenRead("upstream/schemes/schemes/known/alpha_tensor/factorizations_f2.npz"))
using (var reader = new BinaryReader(zip.GetEntry("4,4,4.npy")!.Open()))
{
    reader.ReadBytes(8);
    reader.ReadBytes(reader.ReadUInt16());
    for (int h = 0; h < 48; h++)
    for (int t = 0; t < 47; t++)
        reference[48 * t + h] = (int)(reader.ReadInt64() & 1);
}
var all = new[] { reference }.Concat(seeds).ToArray();
if (all.Length != 48) throw new Exception("Missing formula");
var signatures = all.Select(Signature).ToArray();
string[] gpu = logs.Where(x => x.TryGetProperty("original", out _) || x.TryGetProperty("signature", out _))
    .Select(x => x.TryGetProperty("original", out var q) ? q.GetString()! : x.GetProperty("signature").GetString()!).ToArray();
if (!gpu.SequenceEqual(signatures)) throw new Exception("Different rank signatures");
if (!args.Contains("--verify"))
{
    var checks = all.Select(Witness).ToArray();
    File.WriteAllText(output, JsonSerializer.Serialize(checks));
}
var saved = JsonSerializer.Deserialize<int[][]>(File.ReadAllText(output))!;
if (saved.Length != all.Length) throw new Exception("Missing obstruction");
for (int i = 0; i < all.Length; i++) Check(all[i], saved[i]);
Console.WriteLine($"Verified {saved.Length} identities and obstructions. Witness sizes {saved.Min(x => x.Length)} to {saved.Max(x => x.Length)}.");
Console.WriteLine($"Signature frequencies including reference: {string.Join(",", signatures.GroupBy(x => x).Select(g => g.Count()))}");

// Count the elements of each row space directly by all sixteen XOR combinations.
static string Signature(int[] f)
{
    int Rank(int[] leg)
    {
        HashSet<int> image = [];
        for (int q = 0; q < 16; q++)
        {
            int y = 0;
            for (int i = 0; i < 16; i++)
            if (((q >> (i / 4)) & 1) != 0)
                y ^= leg[i] << (i % 4);
            image.Add(y);
        }
        return BitOperations.Log2((uint)image.Count);
    }
    return string.Join(",", f.Chunk(48).Select(t => string.Concat(t.Chunk(16).Select(Rank).Order())).Order(StringComparer.Ordinal));
}

// Row-reduce the binary Jacobian with the identity attached on the right.
// A zero row with odd right hand side gives a left-nullspace certificate.
static int[] Witness(int[] f)
{
    var pivots = new ulong[2256][];
    for (int i = 0; i < 4096; i++)
    {
        var row = new ulong[101];
        row[37 + i / 64] = 1UL << (i % 64);
        int a = i / 256, b = i / 16 % 16, c = i % 16;
        int e = a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4 ? 1 : 0;
        for (int off = 0; off < 2256; off += 48)
        {
            int u = off + a, v = off + 16 + b, w = off + 32 + c;
            e -= f[u] * f[v] * f[w];
            row[u / 64] |= (ulong)(f[v] * f[w]) << (u % 64);
            row[v / 64] |= (ulong)(f[w] * f[u]) << (v % 64);
            row[w / 64] |= (ulong)(f[u] * f[v]) << (w % 64);
        }
        row[36] = (ulong)((e / 2) & 1);
        for (int j = 35; j >= 0; j--)
        {
            while (row[j] != 0)
            {
                int k = 64 * j + BitOperations.Log2(row[j]);
                if (pivots[k] is not { } pivot)
                { pivots[k] = row; goto independent; }
                for (int h = 0; h < row.Length; h++)
                    row[h] ^= pivot[h];
            }
        }
        if (row[36] != 0)
            return Enumerable.Range(0, 4096).Where(q => ((row[37 + q / 64] >> (q % 64)) & 1) != 0).ToArray();
    independent:
        ;
    }
    throw new Exception("No obstruction found");
}

// Independent replay uses integer scalar sums, no elimination.
static void Check(int[] f, int[] indices)
{
    if (f.Length != 2256 || f.Any(x => (uint)x > 1))
        throw new Exception("Input");
    var e = new int[4096];
    for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
    for (int k = 0; k < 4; k++)
        e[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;
    for (int t = 0; t < 2256; t += 48)
    {
        var columnSums = new int[48];
        foreach (int i in indices)
        {
            int a = i / 256, b = i / 16 % 16, c = i % 16;
            columnSums[a] += f[t + 16 + b] * f[t + 32 + c];
            columnSums[16 + b] += f[t + 32 + c] * f[t + a];
            columnSums[32 + c] += f[t + a] * f[t + 16 + b];
        }
        if (columnSums.Any(x => x % 2 != 0))
            throw new Exception("Jacobian sum");
        for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
        for (int c = 0; c < 16; c++)
            e[256 * a + 16 * b + c] -= f[t + a] * f[t + 16 + b] * f[t + 32 + c];
    }
    if (e.Any(x => x % 2 != 0) || (indices.Sum(i => e[i]) & 3) != 2)
        throw new Exception("Invalid residual witness");
}
