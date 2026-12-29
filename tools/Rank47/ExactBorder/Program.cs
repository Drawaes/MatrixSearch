using System.Text.Json;

namespace ExactBorder;

internal static class Program
{
    // Each index 4*i+j denotes a matrix unit in trace order.
    static int[] E(params int[] indices)
    {
        var v = new int[16];
        foreach (int i in indices)
            v[i]++;
        return v;
    }
    static int[] Difference(int[] a, int[] b) => a.Zip(b, (v, w) => v - w).ToArray();

    // The first factor carries the sign of the whole product.
    static readonly int[][][] Leading =
    [
        [Difference(E(5), E(1,9)), E(7), E(0)],
        [Difference(E(0,11), E(15)), E(1), E(7)],
        [E(0), E(5), Difference(E(8), E(7))],
        [E(5,10), E(8), E(1)],
        [E(10), Difference(E(15), E(8,11)), E(1)],
        [Difference(E(15), E(11)), E(1), Difference(E(7), E(10))],
        [E(5), E(6,7), E(3)],
        [Difference(E(), E(0,1,3)), E(5), E(8)],
        [E(9), E(12), E(0)],
        [Difference(E(8), E(6,7)), E(3), E(5)],
        [E(9), Difference(E(7), E(12)), E(0)]
    ];
    static readonly int[][][] Middle =
    [
        [Difference(E(), E(6,7,12)), E(3), E(9)],
        [E(6,7), E(3), E(13)],
        [E(12), E(2,3), E(9)]
    ];
    static readonly int[][][] Small =
    [
        [Difference(E(14), E(10)), E(10,11), E(15)],
        [E(10,15), E(10,15), E(10,15)],
        [E(0,5), E(0,5), E(0,5)]
    ];

    static IEnumerable<int[][]> Orbit(int[][] term)
    {
        yield return term;
        yield return [term[2], term[0], term[1]];
        yield return [term[1], term[2], term[0]];
    }

    static void AddProduct(int[] tensor, int[][] term, int scale)
    {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                    tensor[256 * i + 16 * j + k] += scale * term[0][i] * term[1][j] * term[2][k];
    }

    static int[] Target()
    {
        var result = new int[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    result[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] = 1;
        return result;
    }

    // Find slopes for the constant term by integral column elimination.
    // Each stored pivot is a linear combination of the original columns.
    sealed record Pivot(int[] Column, int[] Combination);

    static int[] Solve(int[][][] bases, int[] target)
    {
        int n = bases.Length * 48;
        var pivots = new Pivot?[4096];
        var answer = new int[n];
        for (int v = 0; v <= n; v++)
        {
            var col = new int[4096];
            var coeff = new int[n];
            if (v == n)
                col = target.ToArray();
            else
            {
                int[][] term = bases[v / 48].ToArray();
                term[v / 16 % 3] = E(v % 16);
                foreach (var rotated in Orbit(term))
                    AddProduct(col, rotated, 1);
                coeff[v] = -1; // col + A * coeff remains zero during elimination.
            }
            for (int h = 0; h < col.Length; h++)
            {
                int value = col[h];
                if (value == 0)
                    continue;
                if (pivots[h] is not { } p)
                {
                    if (v == n)
                        throw new Exception($"Inconsistent equation at {h}");
                    if (Math.Abs(value) != 1)
                        throw new Exception($"Nonunit pivot at {v}: {value}");
                    if (value < 0)
                    {
                        for (int i = h; i < col.Length; i++)
                            col[i] = -col[i];
                        for (int i = 0; i < n; i++)
                            coeff[i] = -coeff[i];
                    }
                    pivots[h] = new(col, coeff);
                    break;
                }
                for (int i = h; i < col.Length; i++)
                    col[i] -= value * p.Column[i];
                for (int i = 0; i < n; i++)
                    coeff[i] -= value * p.Combination[i];
            }
            if (v == n)
                answer = coeff;
        }
        Console.WriteLine($"Constant system: {n} unknowns, {pivots.Count(v => v != null)} pivots, {answer.Count(v => v != 0)} nonzero slopes, max {answer.Max(Math.Abs)}");
        return answer;
    }

    static void Main()
    {
        var x = Leading.SelectMany(Orbit).ToArray();
        var m = Middle.SelectMany(Orbit).ToArray();
        var s = Orbit(Small[0]).Concat(Small.Skip(1)).ToArray();
        var first = Leading.Select(_ => new[] { E(), E(), E() }).ToArray();
        first[6][0] = Difference(E(9), E(13));
        first[8][2] = Difference(E(), E(2));
        var y = first.SelectMany(Orbit).ToArray();
        var target = Target();
        foreach (var term in s)
            AddProduct(target, term, -1);
        var coeff = Solve([.. Leading, .. Middle], target);
        var slopes = coeff.Chunk(16).Chunk(3).SelectMany(Orbit).ToArray();
        var data = new Identity(x, y, slopes[..33], m, slopes[33..], s);
        Check(data);
        static int[][] Rows(int[][][] terms) => terms.SelectMany(t => t).ToArray();
        var flat = new
        {
            X = Rows(data.X),
            Y = Rows(data.Y),
            W = Rows(data.W),
            M = Rows(data.M),
            D = Rows(data.D),
            S = Rows(data.S)
        };
        File.WriteAllText("border47.json", JsonSerializer.Serialize(flat) + "\n");
    }

    internal sealed record Identity(int[][][] X, int[][][] Y, int[][][] W, int[][][] M, int[][][] D, int[][][] S);

    static void Check(Identity identity)
    {
        var tensor = Enumerable.Range(0, 7).Select(_ => new int[4096]).ToArray();
        void Expand(int offset, params int[][][][] factors)
        {
            for (int r = 0; r < factors[0].Length; r++)
                for (int a = 0; a < factors.Length; a++)
                    for (int b = 0; b < factors.Length; b++)
                        for (int c = 0; c < factors.Length; c++)
                            AddProduct(tensor[offset + a + b + c], [factors[a][r][0], factors[b][r][1], factors[c][r][2]], 1);
        }
        Expand(0, identity.X, identity.Y, identity.W);
        Expand(1, identity.M, identity.D);
        Expand(2, identity.S);
        tensor[2] = Difference(tensor[2], Target());
        Console.WriteLine("Nonzero residuals by degree 0..6: " + string.Join(" ", tensor.Select(t => t.Count(v => v != 0))));
        if (tensor.Take(3).Any(t => t.Any(v => v != 0)))
            throw new Exception("Failed coefficient check");
        // This entry rules out an exact specialization at any nonzero finite t.
        int witness = 256 * 2 + 16 * 3 + 12;
        if (!tensor.Select(t => t[witness]).SequenceEqual(new[] { 0, 0, 0, -1, 0, 0, 0 }))
            throw new Exception("Unexpected finite residual");
    }
}
