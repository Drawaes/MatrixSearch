using System.IO.Compression;
using System.Text.Json;

record Term(int[] A, int[] B, int[] C)
{
    public Term Turn() => new(B, C, A);
}
partial class Search(int p)
{
    static IEnumerable<int> Range(int n) => Enumerable.Range(0, n);
    static void Require(bool ok) { if (!ok) throw new InvalidDataException(); }
    int M(int x) => (x % p + p) % p;
    readonly int[] inverses = Range(p).Select(x => x == 0 ? 0 : Range(p).First(i => i * x % p == 1)).ToArray();
    int Inv(int x) => M(x) == 0 ? throw new DivideByZeroException() : inverses[M(x)];
    int[] Scale(int[] x, int a) => Array.ConvertAll(x, t => M(t * a));
    int[] Norm(int[] x) => Scale(x, Inv(x.First(v => v != 0)));
    int[] Outer(int[] x, int[] y) => x.SelectMany(t => Scale(y, t)).ToArray();
    int[] Pair(Term t) => Outer(t.B, t.C);
    static int[][] Target() => Range(16).Select(a => Range(256).Select(b =>
        b / 64 == a % 4 && b / 16 % 4 == b % 16 / 4 && b % 4 == a / 4 ? 1 : 0).ToArray()).ToArray();

    int[][] Evaluate(Term[] x)
    {
        var val = Range(16).Select(_ => new int[256]).ToArray();
        foreach (var term in x)
            for (int i = 0; i < 16; i++)
            {
                int a = term.A[i];
                if (a == 0)
                    continue;
                for (int j = 0; j < 16; j++)
                {
                    int ab = a * term.B[j];
                    if (ab == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        val[i][16 * j + k] += ab * term.C[k];
                }
            }
        foreach (var row in val)
            for (int i = 0; i < 256; i++)
                row[i] = M(row[i]);
        return val;
    }
    static int Diff(int[][] x, int[][] y) => x.SelectMany(a => a).Zip(y.SelectMany(a => a), (a, b) => a == b ? 0 : 1).Sum();
    Term[] Read(int[] x) => x.Chunk(48).Select(t => new Term(t[..16], t[16..32], t[32..])).ToArray();
    Term[] Binary()
    {
        using var zip = ZipFile.OpenRead("upstream/schemes/schemes/known/alpha_tensor/factorizations_f2.npz");
        using var r = new BinaryReader(zip.GetEntry("4,4,4.npy")!.Open());
        r.ReadBytes(8);
        r.ReadBytes(r.ReadUInt16());
        var v = new int[2256];
        for (int j = 0; j < 48; j++)
            for (int i = 0; i < 47; i++)
                v[i * 48 + j] = (int)(r.ReadInt64() & 1);
        return Read(v);
    }
    Term[] Reference(bool eighths = false)
    {
        var x = new int[48 * 48];
        for (int l = 0; l < 3; l++)
            foreach (var line in File.ReadLines($"results/dyadic-reference/4x4x4_48_rational_{"LRP"[l]}.sms").Skip(2))
            {
                if (line.Length == 0)
                    continue;
                var s = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                int i = int.Parse(s[0]) - 1, j = int.Parse(s[1]) - 1;
                if (i < 0)
                    continue;
                if (l == 2)
                    (i, j) = (j, i % 4 * 4 + i / 4);
                var a = s[2].Split('/');
                x[i * 48 + l * 16 + j] = eighths ? int.Parse(a[0]) * (8 / (a.Length == 2 ? int.Parse(a[1]) : 1)) : M(int.Parse(a[0]) * (a.Length == 2 ? Inv(int.Parse(a[1])) : 1));
            }
        var v = Read(x);
        if (eighths)
            return v;
        Require(Diff(Evaluate(v), Target()) == 0);
        return v;
    }
    Term[] Pilot(int q)
    {
        using var f = JsonDocument.Parse(File.ReadAllBytes($"results/discovery-audit/Gpu/pilot/search-{q}-47-True.json"));
        var root = f.RootElement;
        int i = Range(16).Single(i => root.GetProperty("final")[i].GetInt32() % 32 == 1);
        var x = Read(root.GetProperty("parents")[i].Deserialize<int[]>()!.Select(a => M(a > q / 2 ? a - q : a)).ToArray());
        if (q == p)
            Require(Diff(Evaluate(x), Target()) == root.GetProperty("final")[i].GetInt32() / 32);
        return x;
    }
    class Basis(Search f, int n)
    {
        public List<int> Piv = [];
        public List<int[]> Rows = [];
        public int Rank => Rows.Count;
        public int[] Reduce(int[] x)
        {
            for (int i = 0; i < Rank; i++)
            {
                int a = x[Piv[i]];
                if (a != 0)
                    f.Sub(x, Rows[i], a);
            }
            return x;
        }
        public bool Add(int[] x)
        {
            Reduce(x);
            int k = Array.FindIndex(x, 0, n, t => t != 0);
            if (k < 0)
                return false;
            Piv.Add(k);
            Rows.Add(f.Scale(x, f.Inv(x[k])));
            return true;
        }
    }
    void Sub(int[] x, int[] y, int a)
    {
        for (int i = 0; i < x.Length; i++)
            x[i] = M(x[i] - a * y[i]);
    }
    int Rank(IEnumerable<int[]> m, int n)
    {
        var b = new Basis(this, n);
        foreach (var x in m)
            b.Add([.. x]);
        return b.Rank;
    }
    static Term[] Turn(Term[] x) => Array.ConvertAll(x, t => t.Turn());
    string Line(int[] x) => string.Join(',', Norm(x));
}

