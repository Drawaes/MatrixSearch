using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_repair", EntryPoint = "rank_tail3")]
    private static unsafe partial int TailKernel(float* starts, byte* target, int n, uint* result);

    private static unsafe uint[] TailRanks(float[] starts, int[] target)
    {
        int n = starts.Length / 360;
        if (n * 360 != starts.Length || target.Length != 512)
            throw new ArgumentException("Tail shape");
        var data = Array.ConvertAll(target, x => (byte)x);
        var result = new uint[6 * n];
        fixed (float* a = starts)
        fixed (byte* b = data)
        fixed (uint* c = result)
            if (TailKernel(a, b, n, c) != 0)
                throw new InvalidOperationException("Tail kernel");
        return result;
    }
    private static (int U, int V) TailSlots(int code)
    {
        if (code < 15)
            return (code, -1);
        int u = 1, v = code - 15;
        while (v >= u)
        {
            v -= u;
            u++;
        }
        return (u, v);
    }
    // Rank two on the first flattening forces a basis of two simple
    // matrices in its row space. There are only four projective lines.
    private static int[]? ExactTail(int[] seed, int[] target, int code)
    {
        var (u, v) = TailSlots(code);
        var f = seed.ToArray();
        Array.Clear(f, 24 * u, 24);
        if (v >= 0)
            Array.Clear(f, 24 * v, 24);
        var err = target.ToArray();
        for (int t = 0; t < 360; t += 24)
            for (int k = 0; k < 512; k++)
                err[k] = Mod(err[k] - f[t + (k >> 6)] * f[t + 8 + (k >> 3 & 7)] * f[t + 16 + (k & 7)], 3);
        var rows = new ModularRows(64, 3);
        var basis = new List<int[]>();
        for (int i = 0; i < 8; i++)
        {
            var row = err.AsSpan(64 * i, 64).ToArray();
            if (rows.Add(row.ToArray()))
                basis.Add(row);
        }
        if (basis.Count > (v < 0 ? 1 : 2))
            return null;
        int[] Factor(int[] mat)
        {
            int k = Array.FindIndex(mat, x => x != 0);
            var factors = new int[16];
            for (int i = 0; i < 8; i++)
            {
                factors[i] = mat[i * 8 + (k & 7)];
                factors[8 + i] = mat[(k & 56) + i] * mat[k] % 3;
            }
            return factors;
        }
        if (basis.Count == 1)
        {
            int j = Array.FindIndex(basis[0], x => x != 0);
            int[] leg = Enumerable.Range(0, 8).Select(i => err[i * 64 + j] * basis[0][j] % 3).ToArray();
            var m = basis[0];
            foreach (int pos in new[] { u, v })
            {
                if (pos < 0 || m.All(z => z == 0))
                    break;
                var pair = Factor(m);
                leg.CopyTo(f, 24 * pos);
                pair.CopyTo(f, 24 * pos + 8);
                for (int k = 0; k < 64; k++)
                    m[k] = Mod(m[k] - pair[k / 8] * pair[8 + k % 8], 3);
            }
            if (m.Any(z => z != 0))
                return null;
        }
        else if (basis.Count == 2)
        {
            var a = basis[0];
            var b = basis[1];
            int[]? first = null, second = null;
            foreach (var row in new[] { a, b, a.Zip(b, (x, y) => (x + y) % 3).ToArray(), a.Zip(b, (x, y) => (x + 2 * y) % 3).ToArray() })
            {
                if (SmallFieldRank(row, 3) != 1)
                    continue;
                if (first == null)
                    first = row;
                else
                {
                    second = row;
                    break;
                }
            }
            if (first == null || second == null)
                return null;
            Factor(first).CopyTo(f, 24 * u + 8);
            Factor(second).CopyTo(f, 24 * v + 8);
            int i = Array.FindIndex(first, z => z != 0), j = 0;
            while (j < 64 && (first[i] * second[j] - first[j] * second[i]) % 3 == 0)
                j++;
            int inv = Mod(first[i] * second[j] - first[j] * second[i], 3);
            for (int k = 0; k < 8; k++)
            {
                f[24 * u + k] = Mod((err[64 * k + i] * second[j] - err[64 * k + j] * second[i]) * inv, 3);
                f[24 * v + k] = Mod((first[i] * err[64 * k + j] - first[j] * err[64 * k + i]) * inv, 3);
            }
        }
        return f;
    }

    private static (int[] Lanes, int[]? Found) TailStudy(float[] seeds, ref CoreBlockStats stats)
    {
        int n = seeds.Length / 360;
        var target = FieldTarget(3);
        var scores = TailRanks(seeds, target);
        int[] best = [-1, -1];
        int[] sum = [25, 25];
        int[]? hit = null;
        long passed = 0;
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                int value = (int)(scores[6 * i + j] >> 8);
                if (value < sum[j])
                {
                    sum[j] = value;
                    best[j] = i;
                }
            }
            for (int j = 0; j < 4; j++)
            {
                uint bits = scores[6 * i + 2 + j];
                for (; bits != 0; bits &= bits - 1)
                {
                    passed++;
                    if (hit != null)
                        continue;
                    int code = j * 32 + System.Numerics.BitOperations.TrailingZeroCount(bits);
                    int[] parent = Array.ConvertAll(seeds[(360 * i)..(360 * i + 360)], v => (int)v);
                    var found = ExactTail(parent, target, code);
                    if (found == null)
                        continue;
                    if (BlockResidual(found, 3).Any(z => z != 0))
                        throw new Exception("Tail reconstruction failed");
                    hit = found;
                }
            }
        }
        stats = stats with
        {
            TailOne = stats.TailOne + 15L * n,
            TailTwo = stats.TailTwo + 105L * n,
            BestOne = Math.Min(stats.BestOne, sum[0]),
            BestTwo = Math.Min(stats.BestTwo, sum[1]),
            TailPass = stats.TailPass + passed,
            TailSolved = stats.TailSolved + (hit == null ? 0 : 1)
        };
        return (best, hit);
    }

    private static void TestTail()
    {
        var rng = new Random(731);
        int[] seed = Enumerable.Range(0, 360).Select(_ => rng.Next(3)).ToArray();
        int[] target = FieldTarget(3).Zip(BlockResidual(seed, 3), (a, b) => Mod(a - b, 3)).ToArray();
        uint[] scores = TailRanks(Array.ConvertAll(seed, v => (float)v), target);
        for (int code = 0; code < 120; code++)
        {
            var (u, v) = TailSlots(code);
            var broken = seed.ToArray();
            for (int j = 0; j < 24; j++)
            {
                broken[u * 24 + j] = rng.Next(3);
                if (v >= 0)
                    broken[v * 24 + j] = rng.Next(3);
            }
            var restored = ExactTail(broken, target, code);
            if ((scores[2 + code / 32] & (1u << (code % 32))) == 0 || restored == null ||
                !BlockResidual(restored, 3).SequenceEqual(BlockResidual(seed, 3)))
                throw new Exception("Lost planted tail");
        }
        // Cross-check every decision on an actual imperfect fit as well.
        int[] changed = seed.ToArray();
        for (int j = 0; j < 3; j++)
            changed[24 * j] = (changed[24 * j] + 1) % 3;
        uint[] measured = TailRanks(Array.ConvertAll(changed, v => (float)v), target);
        int[] minima = [int.MaxValue, int.MaxValue];
        var original = BlockResidual(seed, 3);
        for (int code = 0; code < 120; code++)
        {
            var (u, v) = TailSlots(code);
            var x = changed.ToArray();
            Array.Clear(x, u * 24, 24);
            if (v >= 0)
                Array.Clear(x, v * 24, 24);
            var diff = BlockResidual(x, 3).Zip(original, (a, b) => Mod(a - b, 3)).ToArray();
            int sum = 0, max = 0;
            for (int a = 0; a < 3; a++)
            {
                var rows = new ModularRows(64, 3);
                for (int j = 0; j < 8; j++)
                {
                    int[] row = new int[64];
                    for (int k = 0; k < 64; k++)
                        row[k] = diff[(j << (6 - 3 * a)) + ((k / 8) << (6 - 3 * ((a + 1) % 3))) + ((k % 8) << (6 - 3 * ((a + 2) % 3)))];
                    rows.Add(row);
                }
                sum += rows.Count;
                max = Math.Max(max, rows.Count);
            }
            int index = v < 0 ? 0 : 1;
            minima[index] = Math.Min(minima[index], sum * 256 + code);
            if (((measured[2 + code / 32] & (1u << (code % 32))) != 0) != (max <= index + 1))
                throw new Exception("Tail decision mismatch");
        }
        if (measured[0] != minima[0] || measured[1] != minima[1])
            throw new Exception("Tail ordering mismatch");
        int[] one = seed.ToArray();
        Array.Clear(one, 24, 336);
        int[] single = FieldTarget(3).Zip(BlockResidual(one, 3), (a, b) => Mod(a - b, 3)).ToArray();
        var outcome = TailRanks(Array.ConvertAll(one, v => (float)v), single);
        if ((outcome[0] >> 8) != 0 || ExactTail(one, single, 0) == null)
            throw new Exception("Tail rank mismatch");
        Console.WriteLine("All 120 ternary GPU deletion masks and exact tail reconstructions passed.");
    }
}
