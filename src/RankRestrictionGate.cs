using System.Buffers.Binary;

internal static partial class RankGpu
{
    internal sealed record ExactWitness(int Index, int Case, int K, int Visible, int[] Factors, int[] Scores, string Result);
    private static partial class Pencils
    {
        // Compare the original legs across different annihilator completions.
        // Keep the full sorted projective pairs, not just the hot-cache hash.
        static byte[] FactorKey(Pattern p, int[] f)
        {
            Span<uint> a = stackalloc uint[p.Visible];
            for (int i = 0; i < a.Length; i++)
            {
                int u = Mul(Leg(f, i, 1), p.Dual[1]), v = Mul(Leg(f, i, 2), p.Dual[2]);
                a[i] = (uint)Normalize(u) << 16 | (uint)Normalize(v);
            }
            a.Sort();
            byte[] bytes = new byte[2 + 4 * a.Length];
            BinaryPrimitives.WriteUInt16LittleEndian(bytes, checked((ushort)p.Case));
            for (int i = 0; i < a.Length; i++)
                BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(2 + 4 * i), a[i]);
            return bytes;
        }

        // With fewer than eight hidden products there must be nonzero
        // annihilators on both sides. Each unsolved slice uses the same
        // visible coefficients for its left and right contraction.
        static int Joint(float[] target, int[] seed, int k, int m)
        {
            if (m <= 7)
                return 1;
            var left = Enumerable.Range(0, m).Select(i => Leg(seed, i, 1)).ToArray();
            var right = Enumerable.Range(0, m).Select(i => Leg(seed, i, 2)).ToArray();
            var mats = Enumerable.Range(k, 8 - k).Select(t => Enumerable.Range(0, 8).Select(j =>
                Encode(Array.ConvertAll(target[(64 * t + 8 * j)..(64 * t + 8 * j + 8)], v => (int)v))).ToArray()).ToArray();
            List<(int[] Coeff, int[] Values)> Allowed(int[] u, int[] v, int[][] rows)
            {
                var list = new List<(int[], int[])>();
                int[] piv = new int[8], temp = new int[m + 8 - k];
                foreach (int q in points)
                {
                    for (int i = 0; i < m; i++)
                        temp[i] = Scaled(v[i], Dot(q, u[i]));
                    int r = Reduce(temp.AsSpan(0, m), piv);
                    for (int i = 0; i < rows.Length; i++)
                        temp[m + i] = Mul(q, rows[i]);
                    if (r == Reduce(temp, piv))
                        list.Add((temp[..m], temp[m..]));
                }
                return list;
            }
            var a = Allowed(left, right, mats);
            if (a.Count == 0)
                return -1;
            var b = Allowed(right, left, mats.Select(Transpose).ToArray());
            int budget = 4096;
            foreach (var x in a)
                foreach (var y in b)
                {
                    if (--budget < 0)
                        return 0;
                    var piv = new (int L, int R)[16];
                    bool Independent(int l, int r)
                    {
                        while ((l | r) != 0)
                        {
                            int z = l != 0 ? l : r;
                            int t = System.Numerics.BitOperations.TrailingZeroCount((uint)((z & 255) | (z >> 8)));
                            if (At(z, t) == 2)
                            {
                                l = Neg(l);
                                r = Neg(r);
                            }
                            int j = t + (l == 0 ? 8 : 0);
                            if (piv[j] == default)
                            {
                                piv[j] = (l, r);
                                return true;
                            }
                            l = Plus(l, Neg(piv[j].L));
                            r = Plus(r, Neg(piv[j].R));
                        }
                        return false;
                    }
                    for (int i = 0; i < m; i++)
                        Independent(x.Coeff[i], y.Coeff[i]);
                    bool ok = true;
                    for (int i = 0; i < 8 - k; i++)
                        if (Independent(x.Values[i], y.Values[i]))
                        {
                            ok = false;
                            break;
                        }
                    if (ok)
                        return 1;
                }
            return -1;
        }

        static bool Admissible(ref ExactRun s, Restriction item, float[] target, ushort[] data, int[] f,
            int[] scores, bool basic, byte[]? packed, StartIndex? index)
        {
            int k = item.K, m = item.Map.Visible, d = 8 - k, h = 15 - m, limit = h - d + 1;
            bool code = FitsCode(scores, d, h, limit, out string why);
            if (basic && code && limit < 4)
            {
                scores = Screen(data, f, k, m, 4);
                code = FitsCode(scores, d, h, 4, out why);
                s = s with { Rechecked = s.Rechecked + 1 };
            }
            int joint = code && basic ? Joint(target, f, k, m) : 1;
            bool pass = code && basic && joint >= 0;
            s = s with
            {
                CodeChecks = s.CodeChecks + 1,
                CodeRejected = s.CodeRejected + (code ? 0 : 1),
                BasicRejected = s.BasicRejected + (code && !basic ? 1 : 0),
                JointRejected = s.JointRejected + (joint < 0 ? 1 : 0),
                JointUnknown = s.JointUnknown + (joint == 0 ? 1 : 0)
            };
            if (pass || basic && m >= 8)
            {
                var w = new ExactWitness(item.Index, item.Map.Case, k, m, f, scores, !code ? why : joint < 0 ? "joint" : joint == 0 ? "unknown" : "fit");
                s = s with { Witnesses = [.. (s.Witnesses ?? []).TakeLast(15), w] };
                if (packed != null)
                    index!.Witness(packed, System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(w));
            }
            return pass;
        }

        static void ValidateScreen(ExactRun s)
        {
            if (s.Covered < 0 || s.Covered > s.CodeChecks || s.ArchiveSkips < 0 || s.Rechecked < 0 || s.Rechecked > s.CodeChecks ||
               s.CodeRejected < 0 || s.BasicRejected < 0 || s.JointRejected < 0 ||
               s.CodeRejected + s.BasicRejected + s.JointRejected > s.CodeChecks ||
               s.Witnesses?.Length > 16 || s.Witnesses?.Any(w => w.K is not (2 or 3) || w.Visible is < 6 or > 9 ||
                   w.Factors.Length != 360 || w.Scores.Length != contractions[w.K - 2].Length || w.Factors.Any(v => v is < 0 or > 2)) == true)
                throw new InvalidDataException("Invalid restriction evidence");
        }
    }
}
