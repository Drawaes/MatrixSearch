internal static partial class RankGpu
{
    private static int[] ApplySlice(int[] m, int[] v, int p)
    {
        var result = new int[16];
        for (int j = 0; j < 16; j++)
        {
            int sum = 0;
            for (int k = 0; k < 16; k++)
                sum += m[j * 16 + k] * v[k];
            result[j] = sum % p;
        }
        return result;
    }

    // For invertible H, split the common right eigenspaces of H^-1 M_j.
    // Repeated eigenvalues are allowed. No simple-spectrum assumption.
    private static int[]? JointSlices(int[][] matrices, int[][] legs, int axis, int p, Random rng, out bool invertible)
    {
        int[] h = new int[256];
        invertible = false;
        for (int attempt = 0; attempt < 3; attempt++)
        {
            Array.Clear(h);
            for (int j = 0; j < 16; j++)
            {
                int c = attempt == 0 ? 1 : rng.Next(1, p);
                for (int k = 0; k < 256; k++)
                    h[k] = (h[k] + matrices[j][k] * c) % p;
            }
            if (MatrixRank47(h, p) == 16)
            {
                invertible = true;
                break;
            }
        }
        if (!invertible)
            return null;
        int[] Unit(int j)
        {
            var v = new int[16];
            v[j] = 1;
            return v;
        }
        var groups = new List<(int[][] Basis, int[] W)> { (Enumerable.Range(0, 16).Select(Unit).ToArray(), new int[16]) };
        for (int a = 0; a < 16; a++)
        {
            var next = new List<(int[][], int[])>();
            foreach (var (basis, w) in groups)
            {
                var hv = basis.Select(x => ApplySlice(h, x, p)).ToArray();
                var mv = basis.Select(x => ApplySlice(matrices[a], x, p)).ToArray();
                int found = 0;
                for (int lambda = 0; lambda < p && found < basis.Length; lambda++)
                {
                    var span = new ModularRows(16, p);
                    var eigen = new List<int[]>();
                    for (int i = 0; i < basis.Length; i++)
                    {
                        var v = new int[32];
                        for (int j = 0; j < 16; j++)
                            v[j] = Mod(mv[i][j] - lambda * hv[i][j], p);
                        basis[i].CopyTo(v, 16);
                        if (!span.Add(v))
                            eigen.Add(v[16..]);
                    }
                    if (eigen.Count == 0)
                        continue;
                    var coeff = w.ToArray();
                    for (int k = 0; k < 16; k++)
                        coeff[k] = (coeff[k] + lambda * legs[a][k]) % p;
                    next.Add((eigen.ToArray(), coeff));
                    found += eigen.Count;
                }
                if (found != basis.Length)
                    return null;
            }
            groups = next;
        }
        var vectors = groups.SelectMany(g => g.Basis.Select(v => (V: v, g.W))).ToArray();
        var inverse = new ModularRows(16, p);
        var terms = new int[16 * 48];
        for (int t = 0; t < 16; t++)
        {
            var row = new int[32];
            vectors[t].V.CopyTo(row, 0);
            row[t + 16] = 1;
            if (!inverse.Add(row))
                throw new InvalidDataException("Dependent eigenspaces");
            vectors[t].W.CopyTo(terms, t * 48 + 16 * axis);
            ApplySlice(h, vectors[t].V, p).CopyTo(terms, t * 48 + 16 * ((axis + 1) % 3));
        }
        for (int j = 0; j < 16; j++)
        {
            var row = new int[32];
            row[j] = 1;
            inverse.Add(row, false);
            for (int t = 0; t < 16; t++)
                terms[48 * t + 16 * ((axis + 2) % 3) + j] = Mod(-row[16 + t], p);
        }
        return terms;
    }

    private static void TestJointSlices(int p, Random rng)
    {
        int[] source = new int[16 * 48];
        for (int j = 0; j < 16; j++)
            for (int a = 0; a < 3; a++)
                source[j * 48 + 16 * a + j] = 1;
        ChangeAxes(source, MixAxes(rng, p).Where(op => op.Into >= 16).ToArray(), p, false);
        var m = Enumerable.Range(0, 16).Select(i => ProductMatrix(source, i, 0, p)).ToArray();
        var legs = Enumerable.Range(0, 16).Select(i => source.AsSpan(i * 48, 16).ToArray()).ToArray();
        // Mix two slices so that the input basis itself isn't simple.
        for (int j = 0; j < 256; j++)
            m[1][j] = (m[1][j] + m[0][j]) % p;
        legs[0][1] = p - 1;
        var terms = JointSlices(m, legs, 0, p, rng, out _);
        if (terms == null || !FieldImage(source, p).SequenceEqual(FieldImage(terms, p)))
            throw new Exception("Simultaneous recovery failed");
    }
}
