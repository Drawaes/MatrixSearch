partial class Model
{
    // Integral V with V (e0 tensor I)=0. A modular minor of order N-1
    // certifies the rational rank, and the last row of the elimination matrix
    // records which row blocks support the unique dependence.
    public void Collapse()
    {
        const int p = 101;
        int N = n * n * n;
        var random = new Random(42);
        for (int trial = 1; trial <= 1000; trial++)
        {
            int[,] a = new int[N, 2 * N];
            int offset = 0;
            foreach (var block in blocks)
            {
                int r = block.Ch.Length;
                int[] perm = Enumerable.Range(0, n).OrderBy(_ => random.Next()).ToArray();
                int[,] v = new int[n, r], c = new int[n, n];
                for (int i = 0; i < r; i++)
                {
                    v[perm[i], i] = 1;
                    for (int j = r; j < n; j++)
                        v[perm[j], i] = random.Next(-5, 6);
                }
                for (int i = 0; i < n; i++)
                    for (int j = 1; j < n; j++)
                        c[i, j] = random.Next(-5, 6);
                for (int j = r; j < n; j++)
                {
                    c[perm[j], 0] = random.Next(-5, 6);
                    for (int i = 0; i < r; i++)
                        c[perm[i], 0] -= v[perm[j], i] * c[perm[j], 0];
                }
                for (int i = 0; i < r; i++)
                {
                    int check = 0;
                    for (int j = 0; j < n; j++)
                        check += v[j, i] * c[j, 0];
                    if (check != 0)
                        throw new Exception("null vector");
                    for (int j = 0; j < N; j++)
                        a[offset, j] = (v[j / n % n, i] * c[j % n, j / (n * n)] % p + p) % p;
                    a[offset, N + offset] = 1;
                    offset++;
                }
            }
            int rank = 0;
            for (int j = 0; j < N; j++)
            {
                int k = rank;
                while (k < N && a[k, j] == 0)
                    k++;
                if (k == N)
                    continue;
                for (int i = 0; i < 2 * N; i++)
                    (a[k, i], a[rank, i]) = (a[rank, i], a[k, i]);
                int inv = 1;
                while (a[rank, j] * inv % p != 1)
                    inv++;
                for (int i = rank + 1; i < N; i++)
                {
                    int d = (p - a[i, j]) * inv % p;
                    for (int l = 0; l < 2 * N; l++)
                        a[i, l] = (a[i, l] + d * a[rank, l]) % p;
                }
                rank++;
            }
            if (rank != N - 1)
                continue;
            int active = 0;
            offset = 0;
            foreach (var b in blocks)
            {
                int count = 0;
                for (int i = 0; i < b.Ch.Length; i++)
                    count += a[rank, N + offset++] != 0 ? 1 : 0;
                if (count > 0)
                    active++;
            }
            if (active != blocks.Count)
                continue;
            Console.WriteLine($"{Mode} seed=42 trial={trial} N={N} rankMod101={rank} active={active}/{blocks.Count}");
            return;
        }
        throw new Exception("no witness");
    }
}
