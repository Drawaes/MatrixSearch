using System.Numerics;

namespace MatrixResearch;

/// <summary>Finite-field specialization of the order-two border formula.</summary>
public sealed class PrimeSearch : FieldSearch
{
    private readonly Border model = new();
    private readonly Elimination cubic;
    private readonly List<Sparse> extra;
    private readonly List<(int A, int B, Sparse Rem, Sparse Delta)> changes;
    private readonly int[] constraints;

    private PrimeSearch(int p, int gpu, int seed) : base(p, gpu, seed)
    {
        cubic = model.Cubic();
        extra = model.FirstOrder();
        changes = model.Quadratics(extra).ToList();
        var equations = changes.Where(x => x.Rem.Count > 0).ToList();
        constraints = equations.SelectMany(x => x.Rem.Keys).Distinct().Order().ToArray();
        var span = new Elimination();
        foreach (var item in equations)
            span.Insert(item.Rem);
        Check(constraints.Length == 36 && span.Rank == 24 && equations.Count == 110, "Order-two equations");
        Check(Anchor(model.Rows).Obstructions == 0, "Cubic control");
        int[] school = new int[64 * 48];
        for (int i = 0; i < 64; i++)
            for (int a = 0; a < 3; a++)
                school[48 * i + 16 * a + ((Tensor.Target[i] >> (8 - 4 * a)) & 15)] = 1;
        foreach (int a in Axes)
        {
            var x = school.ToArray();
            for (int i = 0; i < 64; i++)
                Array.Clear(x, 48 * i + 16 * a, 16);
            Check(SolveMode(x, a) && school.SequenceEqual(x), "Planted full-mode recovery");
        }
    }

    private Dictionary<char, int[]> Sample(int mask, bool sparse, int expectedRank)
    {
        int[] z = new int[114];
        foreach (var (a, b) in Border.Common)
            z[a] = z[b] = sparse ? 0 : rng.Next(p);
        for (int bit = 0; bit < 6; bit++)
        {
            if ((mask & (1 << bit)) == 0)
                continue;
            var (a, b) = Border.Pairs[bit];
            int pair = sparse ? (rng.Next(2) == 0 ? 1 : p) : rng.Next(1, p * p);
            z[a] = (z[a] + pair / p) % p;
            z[b] = pair % p;
        }
        var rows = Zeros(constraints.Length, 99);
        foreach (var (a, b, rem, _) in changes)
        {
            if (rem.Count == 0)
                continue;
            int u = Border.Omit.Contains(a) ? a : b;
            int j = Array.IndexOf(Border.Keep, u == a ? b : a);
            Check(u >= 0 && j >= 0, "Invalid bilinear support");
            foreach (var (h, c) in rem)
            {
                var row = rows[Array.BinarySearch(constraints, h)];
                row[j] = (row[j] + c.Mod(field) * z[u]) % p;
            }
        }
        var cols = field.Pivots(rows, 99);
        Check(cols.Length == expectedRank, "Stratum rank");
        if (!sparse)
        {
            foreach (int j in Enumerable.Range(0, 99).Except(cols))
                z[Border.Keep[j]] = rng.Next(p);
            for (int i = 0; i < cols.Length; i++)
                z[Border.Keep[cols[i]]] = field.Reduce(-rows[i].Select((v, j) => v * z[Border.Keep[j]]).Sum());
        }
        var trial = model.Rows.ToDictionary(e => e.Key, e => e.Value.Select(field.Reduce).ToArray());
        for (int i = 0; i < 114; i++)
            foreach (var (h, c) in extra[i])
                trial['Y'][h] = (trial['Y'][h] + z[i] * c.Mod(field)) % p;
        foreach (var (a, b, _, delta) in changes)
        {
            int factor = (a < 0 ? 1 : z[a]) * z[b] % p;
            if (factor == 0)
                continue;
            foreach (var (h, c) in delta)
            {
                ref int v = ref trial[h < Border.XSize ? 'W' : 'D'][h % Border.XSize];
                v = (v + factor * c.Mod(field)) % p;
            }
        }
        return trial;
    }

    private static readonly string[] groups = ["XYWZ", "MDE", "SU"];
    private (Dictionary<char, int[]> Model, int Obstructions) Anchor(Dictionary<char, int[]> raw)
    {
        var (rem, weights) = cubic.Reduce(Border.Residual(raw, 3));
        var top = new int[2256];
        var frame = new int[768];
        foreach (var (h, c) in weights)
            if (h < 2256)
                top[h] = c.Mod(field);
            else
                frame[h - 2256] = c.Mod(field);
        Dictionary<char, int[]> source = new(raw) { ['Z'] = top[..1584], ['E'] = top[1584..2016], ['U'] = top[2016..] };
        Dictionary<char, int[]> result = [];
        foreach (string group in groups)
            for (int d = 0; d < group.Length; d++)
            {
                var leg = result[group[d]] = source[group[d]].Select(field.Reduce).ToArray();
                if (d == 0)
                    continue;
                var prev = source[group[d - 1]];
                for (int h = 0; h < leg.Length; h++)
                    for (int j = 0; j < 16; j++)
                        leg[h] = field.Reduce(leg[h] + prev[h / 16 * 16 + j] * frame[h / 16 % 3 * 256 + h % 16 * 16 + j]);
            }
        for (int d = 0; d <= 3; d++)
        {
            var error = Border.Residual(result, d);
            if (d == 3)
                error.Accumulate(rem, -1);
            Check(error.Values.All(c => c.Mod(field) == 0), "Low order or cubic replay");
        }
        return (result, rem.Values.Count(v => v.Mod(field) != 0));
    }

    private int[] Evaluate(Dictionary<char, int[]> data, int t, int[]? desired = null)
    {
        var x = new int[2256];
        int offset = 0;
        foreach (int a in Axes)
        {
            string group = groups[a];
            int[] top = data[group[^1]];
            for (int i = 0; i < top.Length; i++)
            {
                int v = 0;
                for (int d = 0; d < group.Length - 1; d++)
                    v += field.Power(t, d) * data[group[d]][i];
                int scale = i % 48 < 16 ? field.Power(t, a - 2) : 1;
                int power = field.Power(t, group.Length - 1);
                if (desired != null)
                    top[i] = field.Reduce((desired[offset + i] * field.Inverse(scale) - v) * field.Inverse(power));
                x[offset + i] = field.Reduce((v + top[i] * power) * scale);
            }
            offset += top.Length;
        }
        return x;
    }

    /// <summary>Runs the requested masks and optionally saves the best point per field.</summary>
    public static void Run(string[] args)
    {
        var options = new Options(args);
        var primes = options.Values("prime", "7", "11", "13").Select(int.Parse).ToArray();
        var masks = options.Values("families", Enumerable.Range(0, 64).Select(v => v.ToString()).ToArray()).Select(int.Parse).ToArray();
        int seed = options.Number("seed", 47), gpu = options.Number("gpu", 0, 0, 131072);
        int trials = options.Number("trials", 2, 1), sweeps = options.Number("sweeps", 2);
        bool sparse = options.Flag("sparse");
        string? save = options.Text("save");
        options.Finish();
        foreach (int p in primes)
            new PrimeSearch(p, gpu, seed).Search(masks, trials, sweeps, sparse, seed, save);
    }

    private void Search(int[] masks, int trials, int sweeps, bool sparse, int seed, string? save)
    {
        int best = 4097, starts = 0, rejected = 0, solved = 0;
        int[]? winner = null;
        (int Mask, int Trial, int T) origin = default;
        List<object> results = [];
        foreach (int mask in masks)
        {
            Check(mask is >= 0 and < 64, "Mask must be in 0..63");
            int blocks = Axes.Count(i => (mask & (3 << (2 * i))) != 0);
            int rank = 2 * BitOperations.PopCount((uint)mask) + blocks;
            for (int trial = 0; trial < trials; trial++)
            {
                // Replaying one mask must not depend on the preceding trials.
                rng = new Random(unchecked(((seed * 31 + p) * 64 + mask) * 1000003 + trial));
                var (data, obstruction) = Anchor(Sample(mask, sparse, rank));
                List<int> scores = [];
                for (int t = 1; t < p; t++)
                {
                    var x = Evaluate(data, t);
                    if (Errors(x) == 0)
                        Pad(x, 0);
                    if (!Full(x) || !Restore(x))
                    { rejected++; continue; }
                    starts++;
                    int score = Errors(x);
                    for (int step = 0; step < sweeps && score != 0; step++)
                        foreach (bool modes in new[] { true, false })
                        {
                            var y = x.ToArray();
                            if (modes)
                            {
                                foreach (int axis in Order(3))
                                    if (SolveMode(y, axis))
                                    { solved++; break; }
                            }
                            else
                                Sweep(y);
                            if (!Restore(y))
                                continue;
                            int after = Errors(y);
                            if (after <= score)
                                (x, score) = (y, after);
                            if (score == 0)
                                break;
                        }
                    scores.Add(score);
                    if (score >= best)
                        continue;
                    best = score;
                    winner = x;
                    origin = (mask, trial, t);
                    var lifted = data.ToDictionary(e => e.Key, e => e.Value.ToArray());
                    Check(Evaluate(lifted, t, x).SequenceEqual(x), "Top coefficient replay");
                    Check(Axes.All(d => Border.Residual(lifted, d).Values.All(v => v.Mod(field) == 0)), "Lost low orders");
                }
                results.Add(new
                {
                    mask,
                    dimension = 102 - blocks,
                    rank,
                    trial,
                    cubic = obstruction,
                    starts = scores.Count,
                    best = scores.Count == 0 ? (int?)null : scores.Min()
                });
            }
        }
        Record(winner ?? throw new InvalidDataException("No full starts"), best, save);
        if (save != null)
            Options.Write(Path.Combine(save, $"families-p{p}.json"), results);
        Console.WriteLine($"p={p} masks={masks.Length} starts={starts} rejected={rejected} consistent={solved} best={best} mask={origin.Mask} trial={origin.Trial} t={origin.T}");
    }
}
