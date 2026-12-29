using System.IO.Compression;
using System.Numerics;
using System.Security.Cryptography;
using System.Text;
int Norm(int x) => ((x >> BitOperations.TrailingZeroCount((uint)((x & 255) | (x >> 8)))) & 1) != 0 ? x : ((x & 255) << 8) | (x >> 8);
int Leg(ReadOnlySpan<char> v)
{
    int x = 0;
    for (int i = 0; i < 8; i++)
    if (v[i] != '0')
        x |= 1 << (i + 8 * (v[i] - '1'));
    if (x == 0)
        throw new InvalidDataException("zero leg");
    return x;
}
string Key(int id, int[] u, int[] v)
{
    uint[] pairs = new uint[9];
    for (int i = 0; i < 9; i++)
        pairs[i] = ((uint)Norm(u[i]) << 16) | (uint)Norm(v[i]);
    Array.Sort(pairs);
    return string.Create(19, (id, pairs), (s, p) =>
    {
        s[0] = (char)p.id;
        for (int i = 0; i < 9; i++)
        {
            s[1 + 2 * i] = (char)(p.pairs[i] >> 16);
            s[2 + 2 * i] = (char)p.pairs[i];
        }
    });
}
var seen = new HashSet<string>(StringComparer.Ordinal);
foreach (string line in File.ReadLines(Path.Combine(args[0], "replay.csv")))
{
    var p = line.Split(',');
    if (p.Length != 31)
        continue;
    seen.Add(Key(int.Parse(p[0]), p[13..22].Select(int.Parse).ToArray(), p[22..].Select(int.Parse).ToArray()));
}
if (seen.Count != 911) throw new Exception("Invalid baseline");
var rows = new List<(int Level, int Id, int Space, bool Extra, byte[] Data)>();
var shapes = File.ReadLines(Path.Combine(args[0], "RankTriples.csv")).Select(l => l.Split(',')).GroupBy(p => int.Parse(p[0])).ToDictionary(g => g.Key, g => g.First());
int next = 0;
foreach (string path in args.Skip(2))
{
    foreach (string line in File.ReadLines(path))
    {
        var p = line.Split(',');
        if (p[5] != "9")
            continue;
        int id = int.Parse(p[0]);
        var reference = shapes[id];
        if (!p[1..5].SequenceEqual(reference[1..5]) || p[6].Length != 171)
            throw new Exception("Chart mismatch");
        bool extra = reference[5] != "9";
        int[] u = new int[9], v = new int[9];
        for (int i = 0; i < 9; i++)
        { u[i] = Leg(p[6].AsSpan(i * 19 + 3, 8)); v[i] = Leg(p[6].AsSpan(i * 19 + 11, 8)); }
        if (!seen.Add(Key(id, u, v)))
            continue;
        int space = p.Length > 7 ? int.Parse(p[7]) : 0;
        using var stream = new MemoryStream();
        using var w = new BinaryWriter(stream);
        w.Write((ushort)id);
        w.Write(space);
        for (int i = 0; i < 9; i++)
        {
            uint x = 0;
            for (int j = 18; j >= 0; j--)
                x = x * 3 + (uint)(p[6][i * 19 + j] - '0');
            w.Write(x);
        }
        rows.Add((space != 0 ? int.Parse(p[8]) : 12 + next++ / 5000, id, space, extra, stream.ToArray()));
    }
}
using (var dst = File.Create(args[1]))
using (var zip = new BrotliStream(dst, CompressionLevel.Optimal))
using (var writer = new BinaryWriter(zip, Encoding.UTF8))
{
    writer.Write(rows.Count);
    // Visit a basis from each sampled extension before deeper visits.
    foreach (var level in rows.GroupBy(x => x.Level).OrderBy(g => g.Key))
    {
        var groups = level.GroupBy(x => x.Id).Select(g => new Queue<byte[]>(g.Select(x => x.Data))).ToArray();
        while (groups.Length > 0)
        {
            foreach (var q in groups)
                writer.Write(q.Dequeue());
            groups = groups.Where(q => q.Count > 0).ToArray();
        }
    }
}
Console.WriteLine($"Sets {rows.Count} nonminimal {rows.Count(x => x.Extra)} sampled spaces {rows.Where(r => r.Space != 0).Select(r => (r.Id, r.Space)).Distinct().Count()} hash {Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(args[1])))}");
