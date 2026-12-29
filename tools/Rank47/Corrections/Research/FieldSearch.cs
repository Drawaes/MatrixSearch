namespace MatrixResearch;

/// <summary>Common mode updates and full tensor replay for finite-field searches.</summary>
public abstract class FieldSearch
{
    private protected readonly int p, gpu;
    private protected readonly PrimeField field;
    private protected Random rng;
    private protected FieldSearch(int prime, int batch, int seed)
    {
        Check(prime is 7 or 11 or 13, "Expected 7, 11 or 13");
        (p, gpu, field, rng) = (prime, batch, new(prime), new(seed));
    }
    private protected int[] Order(int n)
    {
        var order = Enumerable.Range(0, n).ToArray();
        rng.Shuffle(order);
        return order;
    }
    private protected static int Count(int[] x) => x.Count(v => v != 0);
    private protected int Errors(int[] x) => Count(Tensor.Defect(x, field));
    private protected static bool Full(int[] x) =>
        Enumerable.Range(0, x.Length / 16).All(i => x.AsSpan(i * 16, 16).ContainsAnyExcept(0));
    private protected static int[][] Zeros(int n, int m) => Enumerable.Range(0, n).Select(_ => new int[m]).ToArray();

    private int[][] Pairs(int[] x, int a, int[]? error = null)
    {
        int n = x.Length / 48;
        int[][] pair = Zeros(256, n + (error == null ? 0 : 16));
        for (int j = 0; j < 256; j++)
        {
            for (int r = 0; r < n; r++)
                pair[j][r] = x[48 * r + 16 * ((a + 1) % 3) + j / 16] * x[48 * r + 16 * ((a + 2) % 3) + j % 16] % p;
            if (error != null)
                for (int i = 0; i < 16; i++)
                    pair[j][n + i] = error[Tensor.Index(a, i, j / 16, j % 16)];
        }
        return pair;
    }
    private protected static int[][] Leg(int[] x, int a) => Enumerable.Range(0, x.Length / 48)
        .Select(i => x.AsSpan(48 * i + 16 * a, 16).ToArray()).ToArray();
    private protected static readonly int[] Axes = [0, 1, 2];
    private protected bool Independent(int[] x) => Axes.All(a => field.Pivots(Leg(x, a), 16).Length == 16 &&
        field.Pivots(Pairs(x, a), x.Length / 48).Length == x.Length / 48);
    private protected int[] RankSums(int[] x) => Axes.Select(a => Leg(x, a).Sum(row =>
        field.Pivots(row.Chunk(4).ToArray(), 4).Length)).ToArray();

    private protected bool Restore(int[] x)
    {
        if (Errors(x) == 0)
            return true;
        int n = x.Length / 48;
        for (int pass = 0; pass < 4; pass++)
        {
            foreach (int a in Axes)
            {
                var cols = field.Pivots(Leg(x, a), 16);
                if (cols.Length == 16)
                    continue;
                var order = Enumerable.Range(0, n).OrderByDescending(i =>
                    Count(x.AsSpan(i * 48 + 16 * ((a + 1) % 3), 16).ToArray()) *
                    Count(x.AsSpan(i * 48 + 16 * ((a + 2) % 3), 16).ToArray())).ToArray();
                var rows = field.Pivots(Enumerable.Range(0, 16).Select(j => order.Select(i => x[48 * i + 16 * a + j]).ToArray()).ToArray(), n);
                var free = order.Where((_, i) => !rows.Contains(i)).Reverse();
                foreach (var (j, i) in Enumerable.Range(0, 16).Except(cols).Zip(free))
                {
                    int h = i * 48 + 16 * a + j;
                    x[h] = (x[h] + 1) % p;
                }
            }
            bool changed = false;
            foreach (int a in Axes)
            {
                var cols = field.Pivots(Pairs(x, a), n);
                foreach (int i in Enumerable.Range(0, n).Except(cols))
                {
                    int offset = i * 48 + 16 * ((a + 1 + rng.Next(2)) % 3);
                    int h = Array.FindIndex(x, offset, 16, v => v == 0);
                    if (h < 0)
                        return false;
                    x[h] = 1;
                    changed = true;
                }
            }
            if (!changed)
                return Independent(x);
        }
        return Independent(x);
    }

    // A consistent solution can lose terms. Splitting a surviving product
    // pads the buffer without discarding an exact lower-rank endpoint.
    private protected void Pad(int[] x, int a)
    {
        var live = Enumerable.Range(0, x.Length / 48).Where(t => Axes.All(b =>
            x.AsSpan(48 * t + 16 * b, 16).ContainsAnyExcept(0))).ToArray();
        if (live.Length == 0)
            throw new InvalidDataException("No surviving products");
        foreach (int t in Enumerable.Range(0, x.Length / 48).Except(live))
        {
            for (int i = 0; i < 16; i++)
            {
                int h = 48 * live[0] + 16 * a + i;
                x[h] = x[h] * field.Inverse(2) % p;
            }
            Array.Copy(x, 48 * live[0], x, 48 * t, 48);
        }
        Check(Errors(x) == 0, "Exact padding replay");
    }

    private protected bool SolveMode(int[] x, int axis)
    {
        int n = x.Length / 48;
        var error = Tensor.Defect(x, field);
        var matrix = Pairs(x, axis, error);
        var solve = FieldSolver.Solve(field, matrix, n, rng);
        int[] Update(int[] delta)
        {
            int[] y = [.. x];
            for (int t = 0; t < n; t++)
                for (int i = 0; i < 16; i++)
                {
                    int h = 48 * t + 16 * axis + i;
                    y[h] = (x[h] + delta[n * i + t]) % p;
                }
            return y;
        }
        if (solve.Errors == 0)
        {
            var y = Update(solve.Delta);
            Pad(y, axis);
            y.CopyTo(x, 0);
            return true;
        }
        if (gpu > 0)
        {
            foreach (var candidate in FieldSolver.Shortlist(field, matrix, n, gpu, rng))
            {
                if (candidate.Errors >= Count(error))
                    break;
                var proposal = Update(candidate.Delta);
                Check(Errors(proposal) == candidate.Errors, "CUDA fibre replay");
                if (candidate.Errors == 0)
                    Pad(proposal, axis);
                else if (!Full(proposal) || !Independent(proposal))
                    continue;
                proposal.CopyTo(x, 0);
                return candidate.Errors == 0;
            }
        }
        // The 16 right hand sides affect disjoint fibres.
        var trial = Update(solve.Delta);
        for (int i = 0; i < 16; i++)
        {
            if (solve.Scores[i] >= matrix.Count(row => row[n + i] != 0))
                continue;
            for (int t = 0; t < n; t++)
            {
                int h = t * 48 + axis * 16 + i;
                (x[h], trial[h]) = (trial[h], x[h]);
            }
            if (!Full(x))
                for (int t = 0; t < n; t++)
                {
                    int h = t * 48 + axis * 16 + i;
                    x[h] = trial[h];
                }
        }
        return false;
    }

    private protected void Sweep(int[] x)
    {
        var error = Tensor.Defect(x, field);
        foreach (int a in Order(3))
            foreach (int t in Order(x.Length / 48))
            {
                int o = 48 * t + 16 * a;
                int[] gains = new int[16];
                int[] step = new int[16];
                var pairs = new List<(int J, int K, int Value, int Inv)>();
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        int v = x[48 * t + 16 * ((a + 1) % 3) + j] * x[48 * t + 16 * ((a + 2) % 3) + k] % p;
                        if (v != 0)
                            pairs.Add((j, k, v, field.Inverse(v)));
                    }
                for (int i = 0; i < 16; i++)
                {
                    int[] votes = new int[p];
                    foreach (var (j, k, _, inv) in pairs)
                        votes[error[Tensor.Index(a, i, j, k)] * inv % p]++;
                    step[i] = Array.IndexOf(votes, votes.Max());
                    gains[i] = votes[step[i]] - votes[0];
                }
                if (Enumerable.Range(0, 16).All(i => (x[o + i] + step[i]) % p == 0))
                    step[Enumerable.Range(0, 16).Where(i => x[o + i] != 0).MinBy(i => gains[i])] = 0;
                for (int i = 0; i < 16; i++)
                {
                    x[o + i] = (x[o + i] + step[i]) % p;
                    if (step[i] == 0)
                        continue;
                    foreach (var (j, k, value, _) in pairs)
                    {
                        int h = Tensor.Index(a, i, j, k);
                        error[h] = field.Reduce(error[h] - step[i] * value);
                    }
                }
            }
        Check(Tensor.Defect(x, field).SequenceEqual(error), "Sweep replay");
    }

    private protected void Record(int[] x, int score, string? folder)
    {
        int[] error = Tensor.Defect(x, field);
        Check(x.Length == 47 * 48 && Full(x) && x.All(v => v >= 0 && v < p) && Count(error) == score, "Field leader");
        Check(score == 0 || Independent(x), "Deficient field leader");
        int missed = Tensor.Target.Count(h => error[h] != 0);
        int[] ranks = Axes.Select(a => field.Pivots(Enumerable.Range(0, 16).Select(i =>
            Enumerable.Range(0, 256).Select(j => error[Tensor.Index(a, i, j / 16, j % 16)]).ToArray()).ToArray(), 256).Length).ToArray();
        if (folder != null)
            Options.Write(Path.Combine(folder, $"p{p}.json"), new
            {
                prime = p,
                errors = score,
                factors = x,
                missed,
                extra = score - missed,
                spans = Axes.Select(a => field.Pivots(Leg(x, a), 16).Length),
                paired = Axes.Select(a => field.Pivots(Pairs(x, a), 47).Length),
                residualRanks = ranks
            });
    }
}
