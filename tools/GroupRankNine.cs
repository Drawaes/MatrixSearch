using System.IO.Compression;
using System.Numerics;
using System.Runtime.InteropServices;
record struct Row(ulong One, ulong Two)
{
    internal Row Negative => new(Two, One);
    internal int First => BitOperations.TrailingZeroCount(One | Two);
    internal int At(int bit) => ((One >> bit) & 1) != 0 ? 1 : ((Two >> bit) & 1) != 0 ? 2 : 0;
    internal Row Plus(Row b)
    {
        ulong a0 = ~(One | Two), b0 = ~(b.One | b.Two);
        return new((One & b0) | (a0 & b.One) | (Two & b.Two), (Two & b0) | (a0 & b.Two) | (One & b.One));
    }
}
class Spaces
{
    static string Key(BinaryReader input, int id)
    {
        Span<Row> rows = stackalloc Row[9];
        rows.Clear();
        for (int i = 0; i < 9; i++)
        {
            uint term = input.ReadUInt32() / 27;
            uint left = term % 6561, right = term / 6561;
            ulong x = 0, y = 0;
            for (int j = 0; j < 8; j++, right /= 3)
            {
                if (right % 3 == 1)
                    x |= 1UL << j;
                if (right % 3 == 2)
                    y |= 1UL << j;
            }
            Row h = new(x, y);
            ulong a = 0, b = 0;
            for (int k = 0; k < 8; k++, left /= 3)
            if (left % 3 != 0)
            {
                var z = left % 3 == 1 ? h : h.Negative;
                a |= z.One << (8 * k);
                b |= z.Two << (8 * k);
            }
            rows[i] = new(a, b);
        }
        for (int i = 0; i < 9; i++)
        {
            int next = i;
            for (int j = i + 1; j < 9; j++)
            if (rows[j].First < rows[next].First)
                next = j;
            (rows[i], rows[next]) = (rows[next], rows[i]);
            int pivot = rows[i].First;
            if (pivot == 64)
                break;
            if (rows[i].At(pivot) == 2)
                rows[i] = rows[i].Negative;
            for (int j = 0; j < 9; j++)
            if (i != j && rows[j].At(pivot) != 0)
                rows[j] = rows[j].Plus(rows[j].At(pivot) == 1 ? rows[i].Negative : rows[i]);
        }
        return (char)id + new string(MemoryMarshal.Cast<Row, char>(rows));
    }
    static void Main(string[] args)
    {
        using var r = new BinaryReader(new BrotliStream(File.OpenRead(args[0]), CompressionMode.Decompress));
        int n = r.ReadInt32();
        var first = new Dictionary<string, int>(StringComparer.Ordinal);
        using var writer = new StreamWriter(args[1]);
        int duplicate = 0;
        using var copy = new BinaryReader(new BrotliStream(File.OpenRead(args[0]), CompressionMode.Decompress));
        using var output = new BinaryWriter(new BrotliStream(File.Create(args[2]), CompressionLevel.Optimal));
        output.Write(copy.ReadInt32());
        for (int i = 0; i < n; i++)
        {
            int id = r.ReadUInt16();
            r.ReadInt32();
            var key = Key(r, id);
            if (!first.TryAdd(key, i))
            { writer.WriteLine($"{i},{first[key]}"); duplicate++; }
            output.Write(copy.ReadUInt16());
            copy.ReadInt32();
            output.Write(first[key]);
            output.Write(copy.ReadBytes(36));
        }
        Console.WriteLine($"Sets {n}, distinct matrix spans {first.Count}, duplicates {duplicate}");
    }
}
