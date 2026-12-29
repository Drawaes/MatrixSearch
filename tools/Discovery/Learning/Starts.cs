using System.Text.Json;

internal record Start(string Family, int Seed, double[][] Factors, Metrics Initial)
{
    record Map(int Denominator, int[][] Numerators);
    record Fixture(int FactorDenominator, int[][][] Fixed32Numerators, int[][][] Control16Numerators, Map[] LiftUVW);
    internal static readonly double[][] Rational = Expand();
    internal static readonly double[][] Square = StrassenSquare();

    static double[][] Empty(int rank) => [new double[16 * rank], new double[16 * rank], new double[16 * rank]];

    static double[][] Expand()
    {
        using var stream = typeof(Start).Assembly.GetManifestResourceStream("control.json")!;
        var data = JsonSerializer.Deserialize<Fixture>(stream, new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        var x = Empty(48);
        for (int m = 0; m < 3; m++)
            for (int t = 0; t < 48; t++)
                for (int i = 0; i < 16; i++)
                {
                    Map map = data.LiftUVW[m];
                    double n = t < 32 ? data.Fixed32Numerators[t][m][i] :
                        map.Numerators[i].Zip(data.Control16Numerators[t - 32][m], (a, b) => a * b).Sum() / (double)map.Denominator;
                    x[m][16 * t + i] = n / data.FactorDenominator;
                }
        return x;
    }

    static double[][] StrassenSquare()
    {
        int[][][] s =
        [
            [[1,0,0,1], [1,0,0,1], [1,0,0,1]],
            [[0,0,1,1], [1,0,0,0], [0,1,0,-1]],
            [[1,0,0,0], [0,1,0,-1], [0,0,1,1]],
            [[0,0,0,1], [-1,0,1,0], [1,1,0,0]],
            [[1,1,0,0], [0,0,0,1], [-1,0,1,0]],
            [[-1,0,1,0], [1,1,0,0], [0,0,0,1]],
            [[0,1,0,-1], [0,0,1,1], [1,0,0,0]]
        ];
        var x = Empty(49);
        for (int a = 0; a < 7; a++)
            for (int b = 0; b < 7; b++)
                for (int m = 0; m < 3; m++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            x[m][(7 * a + b) * 16 + (i / 2 * 2 + j / 2) * 4 + i % 2 * 2 + j % 2] = s[a][m][i] * s[b][m][j];
        return x;
    }

    internal static Start[] Batch(int rank, int seed, int count) =>
        Enumerable.Range(0, count).Select(i => Create(rank, seed + i, i % 3)).ToArray();

    static Start Create(int rank, int seed, int family)
    {
        var random = new Random(seed);
        var x = Empty(rank);
        if (family > 0)
        {
            var source = family == 1 ? Square : Rational;
            int[] order = Enumerable.Range(0, source[0].Length / 16).ToArray();
            random.Shuffle(order);
            for (int t = 0; t < rank; t++)
                for (int m = 0; m < 3; m++)
                    Array.Copy(source[m], order[t] * 16, x[m], t * 16, 16);
        }
        foreach (var mode in x)
            for (int j = 0; j < mode.Length; j++)
                mode[j] += (family == 0 ? .45 : .025) * (2 * random.NextDouble() - 1);
        var solver = new Solver(x);
        solver.Balance();
        return new(family switch { 0 => "dense", 1 => "square", _ => "rational" }, seed, solver.X, solver.Measure());
    }
}
