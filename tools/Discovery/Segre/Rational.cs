partial class Search
{
    // Lift the particular F101 witness and check directly over the integers.
    void VerifySigned(int rot, int[] map, int[] a, int[] b, int[] c, int[] ai, int[] bi, int[] ci, Term[] y)
    {
        int[] Signed(int[] x) => Array.ConvertAll(x, t => t > 50 ? t - 101 : t);
        int[] Product(int[] u, int[] v) => Range(16).Select(q => Range(4).Sum(j => u[4 * (q / 4) + j] * v[4 * j + q % 4])).ToArray();
        int[] Transform(int[] l, int[] t, int[] r) => Product(Product(l, t), r);
        int[] twice = Range(16).Select(i => i % 5 == 0 ? 2 : 0).ToArray();
        a = Signed(a);
        b = Signed(b);
        c = Signed(c);
        ai = Signed(Scale(ai, 2));
        bi = Signed(Scale(bi, 2));
        ci = Signed(Scale(ci, 2));
        Require(Product(a, ai).SequenceEqual(twice) && Product(b, bi).SequenceEqual(twice) && Product(c, ci).SequenceEqual(twice));
        Require(rot == 2);
        var src = Turn(Turn(Reference(true)));
        var pilot = Pilot(101);
        var z = new Term[48];
        int Ratio(int[] v, int[] line)
        {
            int i = Array.FindIndex(line, x => x != 0);
            int f = v[i] / line[i];
            Require(f != 0 && v.SequenceEqual(line.Select(x => f * x)));
            return f;
        }
        for (int i = 0; i < 48; i++)
        {
            int t = map[i];
            var s = src[i];
            var u = Signed(t < 47 ? pilot[t].B : Norm(y[t].B));
            var v = Signed(t < 47 ? pilot[t].C : Norm(y[t].C));
            int f = Ratio(Transform(b, s.B, ci), u) * Ratio(Transform(c, s.C, ai), v);
            z[t] = new(Transform(a, s.A, bi).Select(x => checked(x * f)).ToArray(), u, v);
        }
        int denominator = 16 * 16 * 16;
        while (denominator > 1 && z.All(t => t.A.All(a => a % 2 == 0)))
        {
            denominator /= 2;
            z = Array.ConvertAll(z, t => t with { A = Array.ConvertAll(t.A, x => x / 2) });
        }
        var target = Target();
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 256; j++)
                Require(z.Sum(t => (long)t.A[i] * t.B[j / 16] * t.C[j % 16]) == denominator * target[i][j]);
        Log("signed-reference", new { denominator, deleted = Array.IndexOf(map, 47), rot });
        Save("rational", new { denominator, rot, map, G0 = a, G1 = b, G2 = c, terms = z });
    }
}
