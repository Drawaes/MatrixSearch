using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // Transfer common factors using integer division before reducing
        // modulo 2q. Never divide by a non-unit in the residue ring.
        internal static int Redistribute(Span<sbyte> x, int q, Random rng)
        {
            int changed = 0, cap = BitOperations.Log2((uint)q);
            Span<int> powers = stackalloc int[3];
            for (int t = 0; t < x.Length; t += 48)
            {
                for (int a = 0; a < 3; a++)
                {
                    int bits = 0;
                    for (int j = 0; j < 16; j++)
                        bits |= unchecked((byte)x[t + 16 * a + j]);
                    powers[a] = BitOperations.TrailingZeroCount((uint)bits);
                }
                if (powers[0] + powers[1] + powers[2] == 0 || powers.Contains(32))
                    continue;
                // Rotate the donor as well as the destination when a
                // product already carries powers on more than one leg.
                int start = rng.Next(6);
                for (int k = 0; k < 6; k++)
                {
                    int choice = (start + k) % 6, from = choice % 3, to = (from + 1 + choice / 3) % 3;
                    int room = Math.Min(powers[from], cap - powers[to]);
                    if (room <= 0)
                        continue;
                    int shift = room == 1 ? 1 : rng.Next(1, room + 1);
                    for (int j = 0; j < 16; j++)
                    {
                        x[t + 16 * from + j] >>= shift;
                        int i = t + 16 * to + j;
                        x[i] = (sbyte)((((x[i] << shift) + q) & (2 * q - 1)) - q);
                    }
                    changed++;
                    break;
                }
            }
            return changed;
        }

        internal static int FrontierSignatures(Lane lane, int q)
            => lane.Depths.Where(e => e.Modulus == q).DistinctBy(e => string.Join(',', Blocked(e))).Count();

        // A failed equation with a zero binary Jacobian row is itself
        // a certificate. The row is zero iff every term has at most one
        // odd factor at this coordinate. Cache only on retained objects.
        internal static int[] Blocked(Elite e)
        {
            if (e.BlockedRows != null)
                return e.BlockedRows;
            int q = e.Modulus;
            var x = Array.ConvertAll(e.Data, b => (int)(sbyte)b);
            var r = Residual(x, q, 2 * q);
            List<int> rows = [];
            for (int h = 0; h < r.Length; h++)
            {
                if (r[h] != q)
                    continue;
                int t = 0;
                for (; t < x.Length; t += 48)
                {
                    int a = x[t + h / 256], b = x[t + 16 + h / 16 % 16], c = x[t + 32 + h % 16];
                    if (((a & b | b & c | a & c) & 1) != 0)
                        break;
                }
                if (t == x.Length)
                    rows.Add(h);
            }
            return e.BlockedRows = rows.ToArray();
        }

        // At q, keep the best precision and prefer distinct obstruction
        // signatures within one error of it. Other depths rank by precision.
        internal static void RetainDepth(Lane lane, Elite child, int q)
        {
            var pool = lane.Depths;
            int start = 0;
            while (start < pool.Count && pool[start].Modulus > child.Modulus)
                start++;
            int end = start;
            while (end < pool.Count && pool[end].Modulus == child.Modulus)
            {
                if (pool[end].Data.AsSpan().SequenceEqual(child.Data))
                    return;
                end++;
            }
            int pos = start;
            while (pos < end && pool[pos].Precision <= child.Precision)
                pos++;
            if (end - start >= 3 && pos == end)
            {
                if (child.Precision == pool[end - 1].Precision)
                    pos--;
                else if (child.Modulus != q || child.Errors > pool[start].Errors + 1)
                    return;
            }
            pool.Insert(pos, child);
            if (end - start >= 3)
            {
                int victim = end;
                if (child.Modulus == q && pool[end].Errors <= pool[start].Errors + 1)
                {
                    for (int i = start + 1; i <= end; i++)
                        for (int j = start; j < i; j++)
                            if (Blocked(pool[i]).AsSpan().SequenceEqual(Blocked(pool[j])))
                            {
                                victim = i;
                                break;
                            }
                }
                pool.RemoveAt(victim);
                if (victim == pos)
                    return;
            }
            lane.DepthAdmissions++;
        }
    }
}
