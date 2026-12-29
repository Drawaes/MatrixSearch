using System.Numerics;
using System.Text.Json;

internal sealed record Orbit(int Id, int Size, int Dim, int[] Reps, int[,] Sum, int[] Signs, int[] Witness);

internal sealed partial class Group
{
    internal readonly List<Orbit> Types = [];
    internal readonly Dictionary<int, List<int[]>> Layouts = [];
    internal int[] Sizes = [];
    int[] Members(int mask) => Enumerable.Range(0, Order).Where(i => (mask & (1 << i)) != 0).ToArray();

    // Each subgroup is reached by adjoining generators. Retain one generating
    // tuple for each subgroup, then one representative per conjugacy class.
    IEnumerable<(int mask, int[] gens)> Subgroups()
    {
        var seen = new HashSet<int> { 1 };
        var queue = new Queue<(int, int[])>();
        queue.Enqueue((1, []));
        while (queue.TryDequeue(out var item))
        {
            var (mask, gens) = item;
            var members = Members(mask);
            if (Members((1 << Order) - 1).All(g =>
                members.Sum(i => 1 << products[products[g, i], inverses[g]]) >= mask))
                yield return item;
            foreach (int next in Enumerable.Range(1, Order - 1))
            {
                if ((mask & (1 << next)) != 0)
                    continue;
                int[] more = [.. gens, next];
                int m = 1;
                var list = new List<int> { 0 };
                for (int i = 0; i < list.Count; i++)
                    foreach (int a in more)
                    {
                        int k = products[a, list[i]];
                        if ((m & (1 << k)) != 0)
                            continue;
                        m |= 1 << k;
                        list.Add(k);
                    }
                if (seen.Add(m))
                    queue.Enqueue((m, more));
            }
        }
    }

    // Lift a generator sign assignment through the leg permutation action.
    // Bit l changes the sign of output leg l. Even parity preserves a product.
    int[]? Lift(int[] gens, int pattern)
    {
        int[] signs = Enumerable.Repeat(-1, Order).ToArray();
        signs[0] = 0;
        var list = new List<int> { 0 };
        for (int i = 0; i < list.Count; i++)
            for (int j = 0; j < gens.Length; j++)
            {
                int a = gens[j], b = list[i], k = products[a, b];
                int s = (pattern >> (2 * j)) & 3;
                s |= (BitOperations.PopCount((uint)s) % 2) << 2;
                for (int l = 0; l < 3; l++)
                    s ^= ((signs[b] >> Source(actions[a], l)) & 1) << l;
                if (signs[k] == -1)
                    list.Add(k);
                else if (signs[k] != s)
                    return null;
                signs[k] = s;
            }
        return signs;
    }

    static object Entries(int[,] m) => (from i in Enumerable.Range(0, 48)
                                        from j in Enumerable.Range(0, 48)
                                        where m[i, j] != 0
                                        select new[] { i, j, m[i, j] }).ToArray();

    internal void Catalog(string dir)
    {
        List<object> subgroups = [];
        var rng = new Random(4123);
        foreach (var (mask, gens) in Subgroups())
        {
            int[] h = Members(mask);
            List<int> reps = [];
            int covered = 0;
            for (int i = 0; i < Order; i++)
            {
                if ((covered & (1 << i)) != 0)
                    continue;
                reps.Add(i);
                foreach (int a in h)
                    covered |= 1 << products[i, a];
            }
            int lifts = 0, zero = 0, collisions = 0;
            List<int> ids = [];
            List<int[]> extra = [];
            for (int p = 0; p < (1 << (2 * gens.Length)); p++)
            {
                var signs = Lift(gens, p);
                if (signs == null)
                    continue;
                lifts++;
                var sum = new int[48, 48];
                foreach (int a in h)
                    for (int i = 0; i < 48; i++)
                        for (int j = 0; j < 48; j++)
                            sum[i, j] += ((signs[a] >> (i / 16) & 1) == 0 ? 1 : -1) * actions[a][i, j];
                if (Trace(sum) % h.Length != 0)
                    throw new Exception("Dimension");
                if (Enumerable.Range(0, 3).Any(l => !Enumerable.Range(l * 16, 16)
                    .Any(i => Enumerable.Range(0, 48).Any(j => sum[i, j] != 0))))
                { zero++; continue; }
                int before = ids.Count;
                for (int trial = 0; trial < 5; trial++)
                {
                    var w = Apply(sum, Enumerable.Range(0, 48).Select(_ => rng.Next(-23, 24)).ToArray());
                    var v = Tensor(w);
                    if (v.All(x => x == 0))
                        continue;
                    int stabilizer = 0;
                    for (int i = 0; i < Order; i++)
                        if (Tensor(Apply(actions[i], w)).SequenceEqual(v))
                            stabilizer |= 1 << i;
                    if ((stabilizer & mask) != mask)
                        throw new Exception("Lift");
                    if (stabilizer != mask)
                        continue;
                    ids.Add(Types.Count);
                    Types.Add(new(Types.Count, reps.Count, Trace(sum) / h.Length, [.. reps], sum, signs, w));
                    break;
                }

                if (ids.Count == before)
                {
                    // Prove that the full image has a larger stabilizer.
                    bool found = false;
                    for (int i = 0; i < Order && !found; i++)
                    {
                        if (signs[i] >= 0)
                            continue;
                        var transformed = Mul(actions[i], sum);
                        foreach (int s in new[] { 0, 3, 5, 6 })
                        {
                            bool equal = true;
                            for (int row = 0; row < 48; row++)
                                for (int col = 0; col < 48; col++)
                                    if (sum[row, col] != (((s >> (row / 16) & 1) == 0) ? 1 : -1) * transformed[row, col])
                                        equal = false;
                            if (!equal)
                                continue;
                            extra.Add([p, i, s]);
                            found = true;
                            break;
                        }
                    }
                    if (!found)
                        throw new Exception("No collision certificate");
                    collisions++;
                }
            }
            subgroups.Add(new { h, gens, size = reps.Count, lifts, zero, collisions, extra, ids });
        }
        Sizes = Types.Select(x => x.Size).Distinct().OrderDescending().ToArray();
        foreach (int rank in new[] { 46, 47 })
        {
            var counts = new int[Sizes.Length];
            var layouts = Layouts[rank] = [];
            void Visit(int i, int left)
            {
                if (i == counts.Length)
                {
                    if (left == 0)
                        layouts.Add([.. counts]);
                    return;
                }
                for (int n = left / Sizes[i]; n >= 0; n--)
                {
                    counts[i] = n;
                    Visit(i + 1, left - n * Sizes[i]);
                }
            }
            Visit(0, rank);
            long[] ways = new long[rank + 1];
            ways[0] = 1;
            foreach (int s in Sizes)
                for (int a = s; a <= rank; a++)
                    ways[a] += ways[a - s];
            if (ways[rank] != layouts.Count || layouts.Count == 0)
                throw new Exception("Layouts");
        }
        var json = new
        {
            Name,
            Order,
            Equations,
            generators = generators.Select(Entries),
            words,
            subgroups,
            types = Types.Select(t => new { t.Id, t.Size, t.Dim, t.Signs, t.Reps, t.Witness }),
            Sizes,
            Layouts
        };
        File.WriteAllText(Path.Combine(dir, Name + ".json"), JsonSerializer.Serialize(json));
        Console.WriteLine($"{Name,-9} {Order,2} {Equations,4} {subgroups.Count,2} {Types.Count,3} {string.Join('/', Sizes),16} {Layouts[46].Count,5} {Layouts[47].Count,5}");
    }

    internal double[][] Columns(Orbit o)
    {
        var columns = new List<double[]>();
        var blocks = o.Reps.Select(i => Mul(actions[i], o.Sum)).ToArray();
        for (int j = 0; j < 48; j++)
        {
            var col = new double[48 * o.Size];
            for (int i = 0; i < col.Length; i++)
                col[i] = blocks[i / 48][i % 48, j];
            for (int pass = 0; pass < 2; pass++)
                foreach (var q in columns)
                    Fit.Add(col, q, -Fit.Dot(col, q));
            double norm = Math.Sqrt(Fit.Dot(col, col));
            if (norm < 1e-9)
                continue;
            for (int i = 0; i < col.Length; i++)
                col[i] /= norm;
            columns.Add(col);
        }
        if (columns.Count != o.Dim)
            throw new Exception("Basis");
        return [.. columns];
    }
}

internal sealed partial class Group
{
    internal (int I, double W)[][][] Bases = [];
    internal void Prepare() => Bases = Types.Select(o => Columns(o).Select(c => c
        .Select((w, i) => (i, w)).Where(e => Math.Abs(e.w) > 1e-14).ToArray()).ToArray()).ToArray();

    internal Fit Create(int rank, int layout, int seed)
    {
        var rng = new Random(seed);
        List<int> ids = [];
        for (int s = 0; s < Sizes.Length; s++)
        {
            var choices = Types.Where(t => t.Size == Sizes[s]).ToArray();
            for (int i = 0; i < Layouts[rank][layout][s]; i++)
                ids.Add(choices[rng.Next(choices.Length)].Id);
        }
        if (ids.Sum(i => Types[i].Size) != rank)
            throw new Exception("Rank");
        return new Fit(this, [.. ids], Bases);
    }

    internal void VerifyFit(int[] ids, double[] f)
    {
        int offset = 0;
        foreach (int id in ids)
        {
            var type = Types[id];
            for (int a = 1; a <= generators.Length; a++)
                for (int i = 0; i < type.Size; i++)
                {
                    int g = products[a, type.Reps[i]];
                    int j = Array.FindIndex(type.Reps, r => type.Signs[products[inverses[r], g]] >= 0);
                    int signs = type.Signs[products[inverses[type.Reps[j]], g]];
                    for (int row = 0; row < 48; row++)
                    {
                        double val = 0;
                        for (int k = 0; k < 48; k++)
                            val += actions[a][row, k] * f[offset + i * 48 + k];
                        int leg = Source(actions[type.Reps[j]], row / 16);
                        double other = f[offset + j * 48 + row] * (((signs >> leg) & 1) == 0 ? 1 : -1);
                        if (!(Math.Abs(val - other) < 1e-8))
                            throw new Exception("Equivariance");
                    }
                }
            offset += 48 * type.Size;
        }
    }
}

