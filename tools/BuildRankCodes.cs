// Independently derive the count-only conditions from the dual enumerator over F3.
int Pow(int a, int n) { int t = 1; while (n-- > 0) t *= a; return t; }
int Choose(int a, int n) { if (n < 0 || n > a) return 0; int v = 1; for (int i = 1; i <= n; i++) v = v * (a - i + 1) / i; return v; }
var memo = new Dictionary<(int, int), List<int[]>>();
List<int[]> Dual(int h, int d)
{
    if (memo.TryGetValue((h, d), out var prev))
        return prev;
    int e = h - d;
    int[] Digits(int x) => Enumerable.Range(0, e).Select(i => x / Pow(3, i) % 3).ToArray();
    int[][] words = Enumerable.Range(0, Pow(3, e)).Select(Digits).ToArray();
    var options = words.Where(t => t.FirstOrDefault(i => i > 0) != 2).ToArray();
    int[] v = new int[d];
    List<int[]> table = [];
    bool Le(int[] a, int[] b) => a.Zip(b).All(p => p.First <= p.Second);
    var weights = words.Select(w => options.Select(t => w.Zip(t).Sum(p => p.First * p.Second) % 3 == 0 ? 0 : 1).ToArray()).ToArray();
    void Visit(int j, int start)
    {
        if (j < d)
        { for (int t = start; t < options.Length; t++) { v[j] = t; Visit(j + 1, t); } return; }
        var hist = new int[h + 1];
        for (int i = 0; i < words.Length; i++)
            hist[words[i].Count(x => x != 0) + v.Sum(index => weights[i][index])]++;
        int[] need = new int[4];
        for (int l = 1; l <= 4; l++)
        {
            int sum = 0;
            for (int w = 0; w <= h; w++)
            for (int r = 0; r <= l; r++)
                sum += hist[w] * Choose(w, r) * Choose(h - w, l - r) * Pow(-1, r) * Pow(2, l - r);
            if (sum < 0 || sum % (2 * words.Length) != 0)
                throw new Exception("invalid spectrum");
            need[l - 1] = (l == 1 ? 0 : need[l - 2]) + sum / (2 * words.Length);
        }
        if (table.Any(t => Le(t, need)))
            return;
        table.RemoveAll(t => Le(need, t));
        table.Add(need);
    }
    Visit(0, 0);
    memo[(h, d)] = table;
    Console.WriteLine($"h {h} D {d} minimal histograms {table.Count}");

    return table;
}
using var output = new StreamWriter(args[0]);
for (int h = 6; h <= 9; h++)
for (int d = Math.Max(1, h - 3); d <= Math.Min(h, 6); d++)
    foreach (var t in Dual(h, d))
        output.WriteLine($"{h},{d},{string.Join(',', t)}");
