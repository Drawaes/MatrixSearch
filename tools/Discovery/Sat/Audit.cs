static class Audit
{
    // Multiply all pairs of matrix units using the witness. This path uses
    // ordinary row-major output and never reads the generated target tensor.
    public static int Check(string name, int[] x, int p, bool print = false)
    {
        bool corrupted = name.EndsWith("-corrupt");
        bool restricted = corrupted || name.EndsWith("-restricted") || name.EndsWith("-planted-flex");
        var residual = new List<(int A, int B, int C, int D)>();
        var terms = x.Chunk(48).ToArray();
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                var output = new int[16];
                foreach (int[] term in terms)
                {
                    int product = term[a] * term[b + 16];
                    for (int i = 0; i < 4; i++)
                        for (int k = 0; k < 4; k++)
                            output[4 * i + k] += product * term[32 + 4 * k + i];
                }
                if (a % 4 == b / 4 && !(restricted && a is 0 or 15))
                    output[a / 4 * 4 + b % 4] -= corrupted && a == 1 && b == 4 ? -1 : 1;
                for (int j = 0; j < 16; j++)
                {
                    int d = -output[j];
                    if (p > 0)
                        d = (d % p + p) % p;
                    if (d != 0)
                        residual.Add((a, b, 4 * (j % 4) + j / 4, d));
                }
            }
        if (print)
        {
            Console.WriteLine($"{name} residual T - sum, {residual.Count} errors (A,B,C,value)");
            foreach (var item in residual)
                Console.WriteLine(item);
            foreach (int axis in Enumerable.Range(0, 3))
            {
                int[] coords = residual.Select(q => axis == 0 ? q.A : axis == 1 ? q.B : q.C).Distinct().Order().ToArray();
                Console.WriteLine($"axis {axis} [{string.Join(",", coords)}]");
            }
        }
        return residual.Count;
    }
}
