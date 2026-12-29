internal static partial class RankGpu
{
    internal sealed partial class LiveModularOrbit
    {
        internal sealed partial class LoopPlan
        {
            // The selected vertex actions are signed involutions of trace
            // zero. Fixed coordinates and signed two-cycles give orthogonal
            // bases of each two-dimensional eigenspace.
            private static int[][] Eigen(int[] g, int sign)
            {
                List<int[]> basis = [];
                for (int i = 0; i < g.Length; i++)
                {
                    int j = Math.Abs(g[i]) - 1;
                    if (Math.Sign(g[i]) * g[j] != i + 1)
                        throw new InvalidDataException("Expected a vertex involution");
                    if (j < i || j == i && Math.Sign(g[i]) != sign)
                        continue;
                    int[] v = new int[4];
                    v[i] = 1;
                    if (j != i)
                        v[j] = sign * Math.Sign(g[i]);
                    basis.Add(v);
                }
                if (basis.Count != 2)
                    throw new InvalidDataException("Wrong eigenspace dimension");
                return [.. basis];
            }

            // If B is the eigenbasis and L = BA, then choose
            // R = B (B^T B)^(-1) A^(-T) so that R^T L = I.
            private void PureDual(int[] z, int left, int right, int[][] basis, Random rng)
            {
                int det;
                do
                {
                    for (int k = 0; k < 4; k++)
                        z[left + k] = rng.Next(p);
                    det = Mod(z[left] * z[left + 3] - z[left + 1] * z[left + 2], p);
                } while (det == 0);
                for (int k = 0; k < 4; k++)
                {
                    int norm = basis[k % 2].Sum(x => x * x);
                    int adj = (k == 0 || k == 3 ? 1 : -1) * z[left + 3 - k];
                    z[right + k] = Mod(adj * field.Inv[det] * field.Inv[norm], p);
                }
            }
        }
    }
}
