// Multiply each pair of matrix units with the stored factors as written.
// The output leg W is transposed from trace convention here.
internal static class Replay
{
    internal static int[] Profile(Snapshot s)
    {
        int p = s.P;
        int[][] maps = [new int[4096], new int[4096], new int[4096]];
        int errors = 0;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                long[] output = new long[16];
                foreach (var orbit in s.Blocks)
                {
                    var f = orbit.Factors;
                    for (int t = 0; t < f.Length; t += 48)
                    {
                        long product = (long)orbit.Weight * f[t + a] * f[t + 16 + b];
                        for (int c = 0; c < 16; c++)
                            output[c] += product * f[t + 32 + c % 4 * 4 + c / 4];
                    }
                }
                if (a % 4 == b / 4)
                    output[a / 4 * 4 + b % 4]--;
                for (int c = 0; c < 16; c++)
                {
                    int z = (int)((output[c] + p) % p);
                    if (z != 0)
                        errors++;
                    maps[0][a * 256 + b * 16 + c] = maps[1][b * 256 + c * 16 + a] = maps[2][c * 256 + a * 16 + b] = z;
                }
            }
        if (errors != s.Errors)
            throw new Exception("Unit pair replay");
        return maps.Select(matrix => Rank(matrix, p)).ToArray();
    }

    static int Rank(int[] m, int p)
    {
        int r = 0;
        for (int j = 0; j < 256 && r < 16; j++)
        {
            int pivot = r;
            while (pivot < 16 && m[pivot * 256 + j] == 0)
                pivot++;
            if (pivot == 16)
                continue;
            for (int k = j; k < 256; k++)
                (m[r * 256 + k], m[pivot * 256 + k]) = (m[pivot * 256 + k], m[r * 256 + k]);
            for (int i = r + 1; i < 16; i++)
            {
                int a = m[r * 256 + j], b = m[i * 256 + j];
                for (int k = j; k < 256; k++)
                    m[i * 256 + k] = (a * m[i * 256 + k] + (p - b) * m[r * 256 + k]) % p;
            }
            r++;
        }
        return r;
    }
}
