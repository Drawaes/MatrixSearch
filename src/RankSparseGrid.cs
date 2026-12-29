internal static class RankSparseGrid
{
    // Coordinates outside both the residual and the other shift's support
    // cannot cancel an error on that axis. Keep random draws in separate batches.

    internal readonly record struct Move(int Id, int X, int Y, int U, int V, int Cost);
    internal static Move[] Best(RankSparseBatch.Pair[] menu, int p, int[] error, int[] wrong, Random rng, int room)
    {
        if (p is not (3 or 5) || error.Length != 4096 || room <= 0)
            throw new ArgumentOutOfRangeException();
        var best = new PriorityQueue<Move, int>();
        int limit = 4097;
        Span<int> row = stackalloc int[80], col = stackalloc int[80];
        Span<int> aMask = stackalloc int[16], bMask = stackalloc int[16];
        for (int h = 0; h < menu.Length; h++)
        {
            var pair = menu[h];
            var a = pair.A;
            var b = pair.B;
            var cr = pair.Cross;
            int aa = 8 - 4 * a.Axis, bb = 8 - 4 * b.Axis, cc = 8 - 4 * ((b.Axis + 1) % 3);
            int um = 0, vm = 0, km = 0;
            row.Clear();
            col.Clear();
            aMask.Clear();
            bMask.Clear();
            foreach (int n in a.Nonzero)
            {
                aMask[n >> 4] |= 1 << (n & 15);
                vm |= 1 << (n >> 4);
            }
            foreach (int n in b.Nonzero)
            {
                bMask[n & 15] |= 1 << (n >> 4);
                um |= 1 << (n & 15);
            }
            for (int k = 0; k < 16; k++)
                if (cr[k] != 0)
                    km |= 1 << k;
            // Initialize row/column corrections relative to disjoint writes.
            foreach (int n in wrong)
            {
                int x = (n >> aa) & 15, y = (n >> bb) & 15, z = (n >> cc) & 15;
                um |= 1 << x;
                vm |= 1 << y;
                int w = a.Word[16 * y + z], l = b.Word[16 * z + x];
                for (int d = 1; d < p; d++)
                {
                    if (w != 0)
                        row[d * 16 + x] -= w * d % p == error[n] ? 2 : 1;
                    if (l != 0)
                        col[d * 16 + y] -= l * d % p == error[n] ? 2 : 1;
                }
            }
            for (int left = um; left != 0; left &= left - 1)
            {
                int x = System.Numerics.BitOperations.TrailingZeroCount((uint)left);
                for (int right = vm; right != 0; right &= right - 1)
                {
                    int y = System.Numerics.BitOperations.TrailingZeroCount((uint)right);
                    // Only the shared line needs a nonlinear adjustment.
                    int overlap = km | (aMask[y] & bMask[x]);
                    int n = (x << aa) | (y << bb);
                    for (int u = 1; u < p; u++)
                        for (int v = 1; v < p; v++)
                        {
                            int score = a.Nonzero.Length + b.Nonzero.Length + row[16 * u + x] + col[16 * v + y];
                            for (int bits = overlap; bits != 0; bits &= bits - 1)
                            {
                                int z = System.Numerics.BitOperations.TrailingZeroCount((uint)bits);
                                int e = error[n + (z << cc)], w = u * a.Word[16 * y + z], l = v * b.Word[16 * z + x];
                                score += ((w + l + u * v * cr[z]) % p != e ? 1 : 0) + (e != 0 ? 1 : 0) - (w % p != e ? 1 : 0) - (l % p != e ? 1 : 0);
                            }
                            if (score > limit)
                                continue;
                            int key = -score * 65536 - rng.Next(65536);
                            if (best.Count == room)
                            {
                                best.TryPeek(out _, out int t);
                                if (key <= t)
                                    continue;
                                best.Dequeue();
                            }
                            best.Enqueue(new(h, x, y, u, v, score), key);
                            if (best.Count == room)
                                limit = best.Peek().Cost;
                        }
                }
            }
        }
        return best.UnorderedItems.OrderByDescending(x => x.Priority).Select(x => x.Element).ToArray();
    }
}
