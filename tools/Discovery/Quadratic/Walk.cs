sealed class Walk(Random rng, bool real, bool explore, bool dyadic)
{
    readonly Q[] units = real ? [Q.One, -Q.One] : Q.E == 0 ?
        [Q.One, -Q.One, Q.Z, -Q.Z] : [Q.One, -Q.One, Q.Z, -Q.Z, Q.Z.Conj, -Q.Z.Conj];
    public int Flips, NonRealSteps, Raises, Merges, PeakNonReal, Returns, ExtraEdges, Scaled, Low = 100;
    public readonly HashSet<ulong> Fingerprints = [];
    public Leg[][]? Sample;
    readonly HashSet<ulong> seen = [];
    readonly List<(int i, int j, int m)> edges = [];

    // Multiset fingerprint of rank-one tensors, insensitive to unit gauge.
    static ulong Key(Leg[] term)
    {
        Q p = term[0].Projection * term[1].Projection * term[2].Projection;
        ulong z = ((ulong)(uint)p.A << 32) | (uint)p.B;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
        return z ^ (z >> 31);
    }
    static ulong Key(Leg[][] t)
    {
        ulong key = 0;
        foreach (var a in t)
            key += Key(a);
        return key;
    }

    bool CollectAndMerge(ref Leg[][] t)
    {
        edges.Clear();
        for (int i = 0; i < t.Length; i++)
            for (int j = 0; j < i; j++)
            {
                Leg[] a = t[i], b = t[j];
                int first = -1;
                for (int m = 0; m < 3; m++)
                {
                    if (!a[m].Parallel(b[m]))
                        continue;
                    if (first < 0)
                    { edges.Add((i, j, m)); first = m; continue; }
                    int k = 3 - m - first;
                    var u = a[k].Add(b[k], b[m].Pivot * b[first].Pivot, a[m].Pivot * a[first].Pivot);
                    if (u == null)
                        continue;
                    a[k] = u;
                    t = t.Where((_, l) => l != j && (l != i || u.Mask != 0)).ToArray();
                    Merges++;
                    return true;
                }
            }
        return false;
    }

    // Replace two terms by three in one step. Neither new shared leg
    // alone permits an immediate merge back to the source.
    bool Raise(ref Leg[][] t, bool aim = false)
    {
        int best = int.MinValue;
        (int i, int j, int x, int y, Leg ax, Leg by, Leg[] c) choice = default;
        for (int tries = 0; tries < (aim ? 96 : 32); tries++)
        {
            int i = rng.Next(t.Length), j = rng.Next(t.Length);
            Leg[] a = t[i], b = t[j];
            int x = rng.Next(3), y = (x + 1 + rng.Next(2)) % 3, z = 3 - x - y;
            if (a[x].Parallel(b[x]) || a[y].Parallel(b[y]) || a[z].Parallel(b[z]))
                continue;
            Q h = units[rng.Next(units.Length)], u = units[rng.Next(units.Length)];
            var ax = a[x].Add(b[x], -h, Q.One);
            var by = b[y].Add(a[y], u, Q.One);
            var cz = a[z].Add(b[z], -u * h.Conj, Q.One);
            if (ax == null || by == null || cz == null)
                continue;
            var c = (Leg[])a.Clone();
            c[x] = new Leg(b[x].V.Select(v => v * h).ToArray());
            c[z] = cz;
            int score = 0;
            if (aim)
            {
                for (int l = 0; l < t.Length; l++)
                    if (l != i && l != j)
                    {
                        if (ax.Parallel(t[l][x]))
                            score++;
                        if (by.Parallel(t[l][y]))
                            score++;
                        if (cz.Parallel(t[l][z]))
                            score++;
                    }
                score = score * 10000 - ax.Weight - by.Weight - cz.Weight + rng.Next(401);
            }
            if (score > best)
            {
                best = score;
                choice = (i, j, x, y, ax, by, c);
            }
            if (!aim || score > 10000)
                break;
        }
        if (best == int.MinValue)
            return false;
        if (best > 400)
            ExtraEdges++;
        t[choice.i][choice.x] = choice.ax!;
        t[choice.j][choice.y] = choice.by!;
        t = [.. t, choice.c!];
        Raises++;
        return true;
    }

    static int Bonus(Leg[][] t, int i, int j, int m, Leg x)
    {
        int value = 0;
        for (int l = 0; l < t.Length; l++)
        {
            if (l == i || l == j || !x.Parallel(t[l][m]))
                continue;
            value += 450;
            if (t[i][(m + 1) % 3].Parallel(t[l][(m + 1) % 3]) ||
               t[i][(m + 2) % 3].Parallel(t[l][(m + 2) % 3]))
                return 100000;
        }
        return value;
    }

    bool Flip(Leg[][] t, ulong key, bool seek)
    {
        if (edges.Count == 0)
            return false;
        int best = int.MinValue, bi = -1, bj = 0, bx = 0, by = 0;
        Leg? left = null, right = null;
        bool nonReal = false, scaled = false;
        int n = seek ? Math.Min(edges.Count * 4, 20) : 1;
        int start = rng.Next(edges.Count);
        int orientation = rng.Next(4);
        for (int trial = 0; trial < n || (bi < 0 && trial < edges.Count * 4); trial++)
        {
            var (i, j, m) = edges[(start + trial) % edges.Count];
            int mode = (orientation + trial / edges.Count) % 4;
            if ((mode & 1) != 0)
                (i, j) = (j, i);
            int x = (m + 1 + mode / 2) % 3, y = 3 - m - x;
            Leg[] a = t[i], b = t[j];
            if (a[x].Parallel(b[x]) || a[y].Parallel(b[y]))
                continue;
            int choices = units.Length * (dyadic ? 3 : 1);
            int off = rng.Next(choices);
            for (int r = 0; r < choices; r++)
            {
                int pos = (off + r) % choices;
                int scale = pos / units.Length;
                Q u = units[pos % units.Length] * new Q(scale == 1 ? 2 : 1);
                Q d = new(scale == 2 ? 2 : 1);
                var l = a[x].Add(b[x], u * b[m].Pivot, d * a[m].Pivot);
                if (l == null)
                    continue;
                var h = b[y].Add(a[y], -u, d);
                if (h == null)
                    continue;
                Leg oldA = a[x], oldB = b[y];
                ulong baseKey = key - Key(a) - Key(b);
                a[x] = l;
                b[y] = h;
                ulong next = baseKey + Key(a) + Key(b);
                a[x] = oldA;
                b[y] = oldB;
                if (seen.Contains(next))
                    continue;
                int score = oldA.Weight + oldB.Weight - l.Weight - h.Weight + rng.Next(101);
                if (seek)
                    score += Bonus(t, i, j, x, l) + Bonus(t, j, i, y, h);
                if (score > best)
                {
                    best = score;
                    bi = i;
                    bj = j;
                    bx = x;
                    by = y;
                    left = l;
                    right = h;
                    nonReal = u.B != 0;
                    scaled = scale != 0;
                }
                if (!seek || best > 50000)
                    break;
            }
            if (best > 50000)
                break;
        }
        if (bi < 0)
            return false;
        t[bi][bx] = left!;
        t[bj][by] = right!;
        Flips++;
        if (nonReal)
            NonRealSteps++;
        if (scaled)
            Scaled++;
        return true;
    }

    public Leg[][] Run(Leg[][] seed, int steps, int ceiling, bool planted = false)
    {
        Leg[][] t = seed.Select(a => (Leg[])a.Clone()).ToArray();
        if (planted)
        {
            if (!Raise(ref t))
                throw new Exception();
            Tensor.Require(t);
        }
        seen.Clear();
        ulong origin = Key(seed);
        for (int s = 0; ; s++)
        {
            while (CollectAndMerge(ref t))
            { }
            ulong key = Key(t);
            seen.Add(key);
            int nr = 0;
            foreach (var a in t)
                if (a[0].NonReal || a[1].NonReal || a[2].NonReal)
                    nr++;
            PeakNonReal = Math.Max(nr, PeakNonReal);
            if (t.Length < Low || (t.Length == Low && key != origin && (Sample == null || nr > 0 && nr == PeakNonReal)))
            {
                Low = t.Length;
                Sample = key == origin ? null : t.Select(a => (Leg[])a.Clone()).ToArray();
            }
            if (t.Length <= seed.Length && s > 0)
            {
                if (key != origin)
                    Fingerprints.Add(key);
                else
                    Returns++;
            }
            if (t.Length <= 47 || s >= steps || (planted && t.Length <= seed.Length))
                break;
            bool kick = explore && !planted && s % 32 < 8 && steps - s > 24;
            if (!planted && t.Length < ceiling && (edges.Count == 0 || (explore ? kick && rng.Next(2) == 0 : rng.Next(12) == 0)) && Raise(ref t, explore))
                continue;
            if (!Flip(t, key, planted || (!kick && rng.Next(4) != 0)) && (planted || t.Length >= ceiling || !Raise(ref t, explore)))
                break;
        }
        Tensor.Require(t);
        return t;
    }
}
