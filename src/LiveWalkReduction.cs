using System.Numerics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        public sealed class ReductionStats
        {
            public long Samples { get; set; }
            public long Orientations { get; set; }
            public long Relations { get; set; }
            public long MultiTerm { get; set; }
            public long Collapses { get; set; }
            public long GridCandidates { get; set; }
            public long GridCollapses { get; set; }
            public long MultiStep { get; set; }
            public long Endpoints { get; set; }
            public long OneAway { get; set; }
            public long ResidualMoves { get; set; }
            public long ResidualClosures { get; set; }
            public long IntermediateOffers { get; set; }
            public long Shears { get; set; }
            public long MultiShears { get; set; }
            public long Targeted { get; set; }
            public long Improvements { get; set; }
            public long Reinforced { get; set; }
            public int BestPositive { get; set; } = 257;
            public int MaxDepth { get; set; }
            public double CpuMs { get; set; }
        }

        public ReductionStats Reduction { get; set; } = new();

        // Each pivot carries the coordinates of its original columns. Rows
        // have a 16- or 256-entry vector followed by 64 coefficient slots.
        private sealed class Basis(int dimension, int p)
        {
            private readonly int[] pivots = new int[dimension];
            private readonly byte[] storage = new byte[(dimension + 64) * 65];
            private int used;
            private int Stride => dimension + 64;
            public Span<byte> Work => storage.AsSpan(64 * Stride, Stride);

            public void Reset()
            {
                Array.Clear(pivots);
                used = 0;
            }

            public void Outer(int[] f, int a, int b)
            {
                Span<byte> col = Work;
                col.Clear();
                for (int h = 0; h < 16; h++)
                {
                    int x = f[a + h];
                    if (x == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        col[h * 16 + k] = (byte)(x * f[b + k] % p);
                }
            }

            // With term=-1, project a probe onto the nonpivot coordinates
            // without inserting it. Work then contains [d - K gamma | -gamma].
            public bool Reduce(int term)
            {
                Span<byte> v = Work;
                if (term >= 0)
                    v[dimension + term] = 1;
                int row = 0;
                while (row < dimension)
                {
                    int next = v[row..dimension].IndexOfAnyExcept((byte)0);
                    if (next < 0)
                        break;
                    row += next;
                    int pivot = pivots[row], factor = v[row];
                    if (pivot == 0)
                    {
                        if (term < 0)
                        {
                            row++;
                            continue;
                        }
                        Span<byte> dst = storage.AsSpan(used * Stride, Stride);
                        pivots[row] = ++used;
                        v.CopyTo(dst);
                        if (factor != 1)
                        {
                            int inv = Reciprocal(factor, p);
                            for (int h = row; h < dst.Length; h++)
                                dst[h] = (byte)(dst[h] * inv % p);
                        }
                        return false;
                    }
                    Span<byte> basis = storage.AsSpan((pivot - 1) * Stride, Stride);
                    if (p == 2)
                    {
                        var x = MemoryMarshal.Cast<byte, ulong>(v);
                        var y = MemoryMarshal.Cast<byte, ulong>(basis);
                        for (int h = row / 8; h < x.Length; h++)
                            x[h] ^= y[h];
                    }
                    else
                    {
                        for (int h = row; h < v.Length; h++)
                            if (basis[h] != 0)
                                v[h] = (byte)((v[h] + (p - factor) * basis[h]) % p);
                    }
                    row++;
                }
                return v[..dimension].IndexOfAnyExcept((byte)0) < 0;
            }
        }

        internal sealed record Relation(int Axis, byte[] Coefficients, int Weight, int Cell = -1, int Residue = 0);
        internal sealed record Shear(int Axis, int U, int V, ulong Fiber, byte[] Eta, int Alpha, int Score, int Weight);
        internal sealed class Analysis
        {
            public List<Relation> Relations { get; } = [];
            public Relation? OneAway;
            public Shear? Move;
            public int Distance = 257;
        }

        internal sealed class DependencySearch(int p)
        {
            private readonly Basis kr = new(256, p);
            private readonly Basis leg = new(16, p);

            // A reduced combination with >=2 columns and d remaining entries
            // certifies a dependency after at most d matrix-entry edits. This
            // bounds the number of entry edits in the ambient matrix.
            public Analysis Analyze(int[] f, bool target)
            {
                var result = new Analysis();
                int rank = f.Length / Width;
                for (int axis = 0; axis < 3; axis++)
                {
                    int a = 16 * ((axis + 1) % 3), b = 16 * ((axis + 2) % 3);
                    kr.Reset();
                    int start = result.Relations.Count;
                    for (int i = 0; i < rank; i++)
                    {
                        kr.Outer(f, i * Width + a, i * Width + b);
                        bool dependent = kr.Reduce(i);
                        var coeff = kr.Work.Slice(256, rank);
                        int weight = rank - coeff.Count((byte)0);
                        if (dependent)
                            result.Relations.Add(new(axis, coeff.ToArray(), weight));
                        if (weight <= 1)
                            continue;
                        int score = 256 - kr.Work[..256].Count((byte)0);
                        result.Distance = Math.Min(result.Distance, score);
                        if (score == 1 && (result.OneAway == null || result.OneAway.Weight < weight))
                        {
                            int cell = kr.Work[..256].IndexOfAnyExcept((byte)0);
                            result.OneAway = new(axis, coeff.ToArray(), weight, cell, kr.Work[cell]);
                        }
                    }
                    int count = result.Relations.Count - start;
                    if (count > 1)
                        Combine(result.Relations, start, count, rank, axis);
                    if (target)
                        Probe(f, axis, a, b, result);
                }
                return result;
            }

            // Include projectively distinct linear combinations on small
            // kernels. Always retain every fundamental relation.
            private void Combine(List<Relation> relations, int start, int count, int rank, int axis)
            {
                int trials = 0;
                for (int j = 1; j < count && trials < 16; j++)
                {
                    int end = 1;
                    for (int k = 0; k < j && end < 32; k++)
                        end *= p;
                    for (int code = 1; code < end && trials < 16; code++, trials++)
                    {
                        var v = (byte[])relations[start + j].Coefficients.Clone();
                        for (int x = code, k = 0; x != 0; x /= p, k++)
                        {
                            int scale = x % p;
                            var w = relations[start + k].Coefficients;
                            for (int t = 0; t < rank; t++)
                                v[t] = (byte)((v[t] + scale * w[t]) % p);
                        }
                        relations.Add(new(axis, v, rank - v.AsSpan().Count((byte)0)));
                    }
                }
            }

            private int Ratio(int[] f, int term, int basis)
            {
                int k = 0;
                while (f[basis + k] == 0)
                    k++;
                return f[term + k] * Reciprocal(f[basis + k], p) % p;
            }

            private void Fibers(int[] f, int axis, Span<ulong> lines)
            {
                int rank = f.Length / Width;
                lines.Clear();
                for (int i = 0; i < rank; i++)
                {
                    if (lines[i] != 0)
                        continue;
                    ulong mask = 1UL << i;
                    int u = i * Width + axis;
                    for (int j = i + 1; j < rank; j++)
                    {
                        int v = j * Width + axis;
                        int r = Ratio(f, v, u);
                        if (r == 0)
                            continue;
                        int k = 0;
                        while (k < 16 && f[v + k] == f[u + k] * r % p)
                            k++;
                        if (k == 16)
                            mask |= 1UL << j;
                    }
                    for (ulong bits = mask; bits != 0; bits &= bits - 1)
                        lines[BitOperations.TrailingZeroCount(bits)] = mask;
                }
            }

            // For d=u tensor v and eta in the nullspace of the third legs
            // on the union of the two fibers, K' = K + alpha d eta^T.
            // If d=K gamma + r, alpha=-1/(eta^T gamma) gives K' gamma=-r.
            private void Probe(int[] f, int axis, int a, int b, Analysis result)
            {
                int n = f.Length / Width;
                Span<ulong> left = stackalloc ulong[64], right = stackalloc ulong[64], third = stackalloc ulong[64];
                Fibers(f, a, left);
                Fibers(f, b, right);
                Fibers(f, axis * 16, third);
                int probes = 0;
                for (int i = 0; i < n; i++)
                {
                    if (BitOperations.TrailingZeroCount(left[i]) != i)
                        continue;
                    for (int j = 0; j < n; j++)
                    {
                        if (BitOperations.TrailingZeroCount(right[j]) != j)
                            continue;
                        ulong set = left[i] | right[j];
                        if (BitOperations.PopCount(set) <= 2 && (i == j || third[i] != third[j]))
                            continue;
                        leg.Reset();
                        for (ulong mask = set; mask != 0; mask &= mask - 1)
                        {
                            int t = BitOperations.TrailingZeroCount(mask);
                            leg.Work.Clear();
                            for (int k = 0; k < 16; k++)
                                leg.Work[k] = (byte)f[t * Width + 16 * axis + k];
                            if (!leg.Reduce(t))
                                continue;
                            var eta = leg.Work.Slice(16, n);
                            int weight = n - eta.Count((byte)0);
                            int u = i * Width + a, v = j * Width + b;
                            kr.Outer(f, u, v);
                            kr.Reduce(-1);
                            int dot = 0;
                            for (int k = 0; k < n; k++)
                                dot += kr.Work[256 + k] * eta[k];
                            dot %= p;
                            int score = 256 - kr.Work[..256].Count((byte)0);
                            if (dot == 0)
                                score += 257;
                            if (result.Move is not { } best || score < best.Score || score == best.Score && weight > best.Weight)
                                result.Move = new(axis, u, v, left[i], eta.ToArray(), dot == 0 ? 1 : Reciprocal(dot, p), score, weight);
                            if (++probes >= 32)
                                return;
                        }
                    }
                }
            }

            public int[] Apply(int[] f, Shear move)
            {
                var g = (int[])f.Clone();
                int a = move.U % Width, b = move.V % Width;
                for (int i = 0; i < move.Eta.Length; i++)
                {
                    if (move.Eta[i] == 0)
                        continue;
                    bool left = (move.Fiber & (1UL << i)) != 0;
                    int ratio = left ? Ratio(f, i * Width + a, move.U) : Ratio(f, i * Width + b, move.V);
                    int scale = move.Alpha * move.Eta[i] * Reciprocal(ratio, p) % p;
                    int dst = i * Width + (left ? b : a), src = left ? move.V : move.U;
                    for (int k = 0; k < 16; k++)
                        g[dst + k] = (f[dst + k] + scale * f[src + k]) % p;
                }
                return Compact(g);
            }

            // For K lambda = r e_i tensor e_j, subtract lambda_t/lambda_d
            // times the free leg of d. The missing summand is exactly
            // (r/lambda_d) e_i tensor e_j tensor c_d. A true kernel vector
            // has r=0 and deletes d outright.
            public int[] Collapse(int[] f, Relation relation, int drop)
            {
                int[] g = (int[])f.Clone();
                int inv = Reciprocal(relation.Coefficients[drop], p), leg = 16 * relation.Axis;
                for (int i = 0; i < relation.Coefficients.Length; i++)
                {
                    int scale = relation.Coefficients[i] * inv % p;
                    if (scale == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        g[i * Width + leg + k] = Mod(f[i * Width + leg + k] - scale * f[drop * Width + leg + k], p);
                }
                if (relation.Cell >= 0)
                {
                    int offset = drop * Width;
                    int a = offset + (leg + 16) % Width, b = offset + (leg + 32) % Width;
                    Array.Clear(g, offset, Width);
                    Array.Copy(f, offset + leg, g, offset + leg, 16);
                    g[a + relation.Cell / 16] = relation.Residue * inv % p;
                    g[b + relation.Cell % 16] = 1;
                }
                return Compact(g);
            }

            // A modular dependence only proposes an integer-grid rewrite.
            // Try small common denominators, require the relation to vanish
            // over Z, then check divisibility and the signed-byte bounds.
            public int[]? GridCollapse(int[] f, Relation relation, int drop)
            {
                int inv = Reciprocal(relation.Coefficients[drop], p);
                int leg = 16 * relation.Axis, a = (leg + 16) % Width, b = (leg + 32) % Width;
                Span<int> weights = stackalloc int[relation.Coefficients.Length];
                for (int d = 1; d <= 8; d++)
                {
                    for (int i = 0; i < weights.Length; i++)
                    {
                        int w = relation.Coefficients[i] * inv * d % p;
                        weights[i] = w > p / 2 ? w - p : w;
                    }
                    bool ok = true;
                    for (int cell = 0; cell < 256 && ok; cell++)
                    {
                        int sum = 0;
                        for (int i = 0; i < weights.Length; i++)
                            sum += weights[i] * f[i * Width + a + cell / 16] * f[i * Width + b + cell % 16];
                        ok = sum == 0;
                    }
                    if (!ok)
                        continue;
                    int[] g = (int[])f.Clone();
                    for (int i = 0; i < weights.Length && ok; i++)
                        for (int k = 0; k < 16; k++)
                        {
                            int dst = i * Width + leg + k;
                            int val = d * f[dst] - weights[i] * f[drop * Width + leg + k];
                            if (val % d != 0 || Math.Abs(val) > 127 * d)
                            {
                                ok = false;
                                break;
                            }
                            g[dst] = val / d;
                        }
                    if (ok)
                        return Compact(g);
                }
                return null;
            }

            private static int[] Compact(int[] f)
            {
                int dst = 0;
                for (int i = 0; i < f.Length; i += Width)
                {
                    if (!f.AsSpan(i, 16).ContainsAnyExcept(0) || !f.AsSpan(i + 16, 16).ContainsAnyExcept(0) ||
                        !f.AsSpan(i + 32, 16).ContainsAnyExcept(0))
                        continue;
                    if (dst != i)
                        Array.Copy(f, i, f, dst, Width);
                    dst += Width;
                }
                return dst == f.Length ? f : f[..dst];
            }
        }
    }
}
