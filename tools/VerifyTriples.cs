// Recompute spans with descending pivots, then solve and verify the contractions.
using System.Numerics;
using System.Text.Json;
Directory.SetCurrentDirectory(args[0]);
var tensor = JsonDocument.Parse(File.ReadAllText("RankCore.json")).RootElement.GetProperty("tensorNumerators")
    .EnumerateArray().SelectMany(x => x.EnumerateArray()).SelectMany(x => x.EnumerateArray()).Select(x => (x.GetInt32() % 3 + 3) % 3).ToArray();
static int Digit(ulong x, int i) => (int)((x >> i & 1) + 2 * (x >> (i + 32) & 1));
static int Top(ulong x) => BitOperations.Log2((uint)(x | (x >> 32)));
static ulong Neg(ulong x) => BitOperations.RotateLeft(x, 32);
static ulong Scale(ulong x, int t) => t == 1 ? x : t == 0 ? 0 : Neg(x);
static ulong Canon(ulong x) => Digit(x, Top(x)) == 2 ? Neg(x) : x;
static ulong Add(ulong x, ulong y)
{
    ulong vacant = ~(x | Neg(x)), free = ~(y | Neg(y));
    return (vacant & y) | (free & x) | Neg(x & y);
}
static ulong Pack(IEnumerable<int> v)
{
    int i = 0;
    ulong z = 0;
    foreach (int x in v)
    { if (x != 0) z |= 1UL << (i + 32 * (x - 1)); i++; }
    return z;
}
static IEnumerable<ulong> Lines(int n)
{
    for (int t = 1; t < Math.Pow(3, n); t++)
    {
        int q = t;
        ulong v = 0;
        for (int j = 0; q != 0; j++, q /= 3)
        if (q % 3 != 0)
            v |= 1UL << (j + 32 * (q % 3 - 1));
        if (Canon(v) == v)
            yield return v;
    }
}
static bool Put(Span<ulong> piv, ulong v)
{
    while (v != 0)
    {
        int i = Top(v);
        v = Canon(v);
        if (piv[i] == 0)
        { piv[i] = v; return true; }
        v = Add(v, Neg(piv[i]));
    }
    return false;
}
static int Rank(IEnumerable<ulong> rows)
{
    Span<ulong> p = stackalloc ulong[32];
    p.Clear();
    int r = 0;
    foreach (var v in rows)
    if (Put(p, v))
        r++;
    return r;
}
static ulong Rem(ulong[] p, ulong v)
{
    for (int i = p.Length - 1; i >= 0; i--)
    if (p[i] != 0)
        v = Add(v, Scale(Neg(p[i]), Digit(v, i)));
    return Canon(v);
}
static ulong Coordinates(ulong[] basis, ulong target)
{
    ulong[] p = new ulong[24], tags = new ulong[24];
    for (int i = 0; i < basis.Length; i++)
    {
        ulong z = basis[i], w = 1UL << i;
        while (z != 0)
        {
            int j = Top(z);
            if (Digit(z, j) == 2)
            { z = Neg(z); w = Neg(w); }
            if (p[j] == 0)
            { p[j] = z; tags[j] = w; break; }
            z = Add(z, Neg(p[j]));
            w = Add(w, Neg(tags[j]));
        }
        if (z == 0)
            throw new Exception("dependent basis");
    }
    ulong answer = 0;
    while (target != 0)
    {
        int j = Top(target), k = Digit(target, j);
        if (p[j] == 0)
            throw new Exception("outside basis");
        target = Add(target, Scale(Neg(p[j]), k));
        answer = Add(answer, Scale(tags[j], k));
    }
    return answer;
}
static int Dot(ulong x, ulong y) => (18 + BitOperations.PopCount(x & y) - BitOperations.PopCount(x & Neg(y))) % 3;
static string Vec(ulong v, int n) => string.Concat(Enumerable.Range(0, n).Select(i => Digit(v, i)));
var kinds = File.ReadLines("results.csv").Skip(1).Select(l => l.Replace("\"", "").Split(',')).ToDictionary(t => t[0], t => t[1]);
var directions = Lines(3).ToArray();
var normals = directions.Select(t =>
{
    ulong v = 0;
    for (int i = 0; i < 3; i++)
    if (Digit(t, i) != 0)
    { v = Scale(t, Digit(t, i)); break; }
    return v;
}).OrderBy(t => Digit(t, 0) + Digit(t, 1) * 3 + Digit(t, 2) * 9).ToArray();
var output = new List<string>();
bool deep = args.Skip(1).Contains("--deep");
bool expandNine = args.Skip(1).Contains("--nine");
var rng = new Random(7789);
foreach (var text in File.ReadLines("representatives.csv"))
{
    var t = text.Split(',');
    var id = t[10];
    string kind = kinds[id];
    if ((expandNine || deep) && !kind.StartsWith("open"))
        continue;
    int localSize = kind == "open9" ? 9 : (id is "79" or "858" ? 7 : 8);
    int axis = int.Parse(t[0]);
    int[][] change = t[1..4].Select(s => s.Select(x => x - '0').ToArray()).ToArray();
    int Raw(int i, int j, int k) => tensor[axis == 0 ? 64 * i + 8 * j + k : axis == 1 ? 64 * k + 8 * i + j : 64 * j + 8 * k + i];
    bool flip = int.Parse(t[7]) < int.Parse(t[8]);
    int Value(int h, int j, int k) => Enumerable.Range(0, 8).Sum(i => change[h][i] * (flip ? Raw(i, k, j) : Raw(i, j, k))) % 3;
    var rows = Enumerable.Range(0, 8).Select(j => Pack(Enumerable.Range(0, 24).Select(n => Value(n / 8, j, n % 8)))).ToArray();
    ulong[] tmp = new ulong[24];
    var pick = Enumerable.Range(0, 8).Reverse().Where(i => Put(tmp, rows[i])).ToArray();
    var expand = rows.Select(v => Coordinates(pick.Select(j => rows[j]).ToArray(), v)).ToArray();
    var columns = Enumerable.Range(0, 8).Select(k => Pack(Enumerable.Range(0, 3).SelectMany(h => pick.Select(j => Value(h, j, k))))).ToArray();
    ulong[] piv = new ulong[24];
    int c = columns.Count(v => Put(piv, v)), b = pick.Length;
    if (c < 7 || b > c)
        throw new Exception("wrong orientation");
    var buckets = new Dictionary<ulong, List<(int type, ulong left, ulong pair)>> { { 0, [] } };
    foreach (var v in Lines(b))
    for (int j = 0; j < 13; j++)
    {
        ulong p = 0;
        for (int i = 0; i < 3; i++)
            p |= Scale(v, Digit(normals[j], i)) << (i * b);
        ulong key = Rem(piv, p);
        if (!buckets.TryGetValue(key, out var set))
            buckets[key] = set = [];
        set.Add((j, v, p));
    }
    var z = buckets[0];
    int baseRank = Rank(z.Select(r => r.pair));
    var catalog = buckets.Where(l => l.Key != 0).Select(l => (l.Key, n: l.Value.Select(g => g.type).Distinct().Count()))
        .OrderByDescending(g => g.n).ThenByDescending(g => g.Key).ToArray();
    var index = catalog.Select((q, i) => (q.Key, i)).ToDictionary(q => q.Key, q => q.i);
    int accepted = 0, branches = 0, bases = 0, tried = 0;
    bool closed = kind == "cross" || kind == "capacity";
    bool stop = false;
    int emitted = 0, work = 0;
    (ulong b, ulong[] image)[]? checks = null;
    bool CanHide((ulong a, ulong l, ulong r)[] terms)
    {
        checks ??= Lines(8).Select(v => (v, Enumerable.Range(0, 8).Select(i => Pack(Enumerable.Range(0, 8).Select(k =>
            Enumerable.Range(0, 8).Sum(j => Digit(v, j) * (flip ? Raw(i, k, j) : Raw(i, j, k))) % 3))).ToArray()))
            .Where(q => Rank(q.Item2.Concat(terms.Select(h => h.r))) == c).ToArray();
        var pass = checks.Where(q =>
        {
            var active = terms.Where(u => Dot(u.l, q.b) != 0).Select(u => u.r).ToArray();
            return Rank(active) == Rank(active.Concat(q.image));
        }).ToArray();
        for (int i = 0; i < pass.Length; i++)
        for (int j = 0; j < i; j++)
        {
            var a = pass[i];
            var b2 = pass[j];
            var generators = terms.Select(r => Scale(r.r, Dot(a.b, r.l)) | (Scale(r.r, Dot(b2.b, r.l)) << 8)).ToArray();
            if (Rank(generators) == Rank(generators.Concat(a.image.Zip(b2.image, (p, q) => p | (q << 8)))))
                return true;
        }
        return false;
    }
    void Try(ulong[] keys, int dim)
    {
        if (stop || expandNine && dim != 9 || deep && dim != localSize)
            return;
        var all = keys.Where(buckets.ContainsKey).SelectMany(k => buckets[k]).ToArray();
        if (Rank(all.Select(x => x.pair)) != dim)
            return;
        if (kind == "span" || (kind != "open8" && dim < 9))
            throw new Exception($"unexpected solution {id}");
        branches++;
        int before = accepted, nodes = 0;
        if (expandNine)
            rng.Shuffle(all);
        int[] caps = t[6].Select(x => x - '0').ToArray();
        var basis = new (int type, ulong left, ulong pair)[dim];
        var selected = new ulong[24];
        void Walk(int offset, int depth)
        {
            if (stop || expandNine && (accepted - before >= 12 || ++nodes > 5000))
                return;
            if (expandNine && ++work > 4000000)
            { stop = true; return; }
            if (depth == dim)
            {
                bases++;
                var vectors = basis.Select(y => y.pair).ToArray();
                var coords = columns.Select(v => Coordinates(vectors, v)).ToArray();
                var terms = basis.Select((q, i) => (a: normals[q.type], l: Pack(expand.Select(x => Dot(x, q.left))), r: Pack(coords.Select(x => Digit(x, i))))).ToArray();
                if (terms.Any(r => r.r == 0 || r.l == 0))
                {
                    if (expandNine)
                        return;
                    throw new Exception("empty factor");
                }
                for (int h = 0; h < 3; h++)
                for (int j = 0; j < 8; j++)
                for (int k = 0; k < 8; k++)
                    if (terms.Sum(w => Digit(w.a, h) * Digit(w.l, j) * Digit(w.r, k)) % 3 != Value(h, j, k))
                        throw new Exception("bad seed");
                if (closed)
                {
                    if (kind == "capacity" || CanHide(terms))
                        throw new Exception($"unconfirmed exclusion {id}");
                    return;
                }
                string packed = string.Concat(terms.Select(w => Vec(w.a, 3) + Vec(flip ? w.r : w.l, 8) + Vec(flip ? w.l : w.r, 8)));
                output.Add(string.Join(',', id, axis, t[1], t[2], t[3], dim, packed) + (expandNine ? $",{branches},{accepted - before},{kind}" : ""));
                accepted++;
                stop = !expandNine && accepted >= (deep ? 100000 : 8);
                return;
            }
            for (int i = offset; i <= all.Length - dim + depth && !stop; i++)
            {
                var v = all[i];
                if (dim == 9 && (!expandNine || kind == "open9") && caps[v.type] == 0)
                    continue;
                var rem = Rem(selected, v.pair);
                if (rem == 0)
                    continue;
                int k = Top(rem);
                selected[k] = rem;
                basis[depth] = v;
                caps[v.type]--;
                Walk(i + 1, depth + 1);
                caps[v.type]++;
                selected[k] = 0;
            }
        }
        Walk(0, 0);
        if (expandNine && accepted > before && ++emitted >= 2048)
            stop = true;
        if (!deep && accepted > 0 && dim < 9)
            stop = true;
    }
    if (baseRank == c)
        Try([0], c);
    foreach (var p in catalog)
    {
        if (stop || baseRank + p.n < c + 1)
            break;
        Try([0, p.Key], c + 1);
    }
    if (c == 7 && (!deep || localSize == 9) && !stop)
    for (int i = 0; i < catalog.Length && !stop; i++)
    {
        var u = catalog[i];
        if (baseRank + 4 * u.n < 9)
            break;
        for (int j = i + 1; j < catalog.Length && !stop; j++)
        {
            var v = catalog[j];
            int need = 9 - baseRank - u.n - v.n;
            if (2 * v.n < need)
                break;
            var p = Canon(Add(u.Key, v.Key));
            var q = Canon(Add(u.Key, Neg(v.Key)));
            int a = index.GetValueOrDefault(p, int.MaxValue), b2 = index.GetValueOrDefault(q, int.MaxValue);
            if (a < j || b2 < j)
                continue;
            if ((a == int.MaxValue ? 0 : catalog[a].n) + (b2 == int.MaxValue ? 0 : catalog[b2].n) < need)
                continue;
            tried++;
            Try([0, u.Key, v.Key, p, q], 9);
        }
    }
    Console.WriteLine($"{id} {kind} tested={tried} spans={branches} bases={bases} seeds={accepted}");
    if (!expandNine && kind.StartsWith("open") && accepted == 0)
        throw new Exception($"missing seed {id}");
}
if (expandNine)
{
    File.WriteAllLines("nines.csv", output);
    Console.WriteLine($"Generated {output.Count} exact local bases.");
    return;
}
if (kinds.Count != 107 || output.Select(s => s.Split(',')[0]).Distinct().Count() != 38) throw new Exception("incomplete");
File.WriteAllLines(deep ? "Extend.csv" : "RankTriples.csv", output);
Console.WriteLine($"Processed local charts. {output.Count} exact local seeds for 38 open representatives.");
