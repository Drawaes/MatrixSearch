using System.IO.Compression;
using System.Numerics;
using System.Buffers.Binary;
using var zip = new BrotliStream(File.OpenRead(args[0]), CompressionMode.Decompress);
int count = new BinaryReader(zip).ReadInt32();
byte[] raw = new byte[42 * count];
zip.ReadExactly(raw);
(int, int) Read(int i, Span<UInt128> products, Span<UInt128> slices)
{
    int t = i * 42;
    slices.Clear();
    for (int j = 0; j < 9; j++)
    {
        uint word = BinaryPrimitives.ReadUInt32LittleEndian(raw.AsSpan(t + 6 + 4 * j));
        uint u = word / 27 % 6561, v = word / (27 * 6561), a = word % 27;
        ulong x = 0, y = 0;
        for (int h = 0; h < 8; h++, u /= 3)
        {
            if (u % 3 == 1)
                x |= 1UL << (8 * h);
            if (u % 3 == 2)
                y |= 1UL << (8 * h);
        }
        UInt128 w = ((UInt128)y << 64) | x;
        UInt128 z = 0;
        for (int h = 0; h < 8; h++, v /= 3)
        if (v % 3 != 0)
            z |= (v % 3 == 1 ? w : Neg(w)) << h;
        if (z == 0 || a == 0)
            throw new Exception("empty term");
        products[j] = z;
        for (int h = 0; h < 3; h++, a /= 3)
        if (a % 3 != 0)
            slices[h] = Add(slices[h], a % 3 == 1 ? z : Neg(z));
    }
    return (BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(t)), BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(t + 2)));
}
static UInt128 Neg(UInt128 x) => UInt128.RotateLeft(x, 64);
static UInt128 Add(UInt128 x, UInt128 y) => (x & ~(y | Neg(y))) | (y & ~(x | Neg(x))) | Neg(x & y);
static int Dim(ReadOnlySpan<UInt128> rows)
{
    Span<UInt128> p = stackalloc UInt128[64];
    p.Clear();
    int d = 0;
    foreach (var row in rows)
    {
        var v = row;
        while (v != 0)
        {
            int top = BitOperations.Log2((ulong)(v | Neg(v)));
            if ((v >> top & 1) == 0)
                v = Neg(v);
            if (p[top] == 0)
            { p[top] = v; d++; break; }
            v = Add(v, Neg(p[top]));
        }
    }
    return d;
}
var reference = new Dictionary<int, UInt128[]>();
foreach (var l in File.ReadLines(args[1]))
{
    var p = l.Split(',');
    int id = int.Parse(p[0]);
    if (reference.ContainsKey(id))
        continue;
    var s = new UInt128[3];
    for (int i = 0; i < int.Parse(p[5]); i++)
    {
        var word = p[6].Substring(i * 19, 19);
        for (int h = 0; h < 3; h++)
        for (int j = 0; j < 8; j++)
        for (int k = 0; k < 8; k++)
        {
            int val = (word[h] - 48) * (word[3 + j] - 48) * (word[11 + k] - 48) % 3;
            if (val > 0)
                s[h] = Add(s[h], (UInt128)1 << (8 * j + k + 64 * (val - 1)));
        }
    }
    reference[id] = s;
}
int refs = 0;
Span<UInt128> table = stackalloc UInt128[18], target = stackalloc UInt128[3];
for (int i = 0; i < count; i++)
{
    var (id, prior) = Read(i, table, target);
    if (!target.SequenceEqual(reference[id]))
        throw new Exception($"wrong slice {i}");
    if (prior == i)
        continue;
    if (prior < 0 || prior >= i || Read(prior, table[9..], target) != (id, prior))
        throw new Exception("bad link");
    int d = Dim(table);
    if (Dim(table[9..]) != d || Dim(table[..9]) != d)
        throw new Exception($"unequal span {i}");
    refs++;
}
Console.WriteLine($"Confirmed {count} restrictions and {refs} exact span equalities by descending pivots.");
if (refs != 677212 || count != 1114992) throw new Exception("wrong counts");
