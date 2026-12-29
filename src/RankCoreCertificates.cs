using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

internal static partial class RankGpu
{
    private static class CoreCertificates
    {
        internal sealed record Decision(int Mask, int Representative, string Digest, int Axis, int Seed,
            int FirstRank, int Image, int WedgeRank, int Ceiling, int Prime = 3, int ProjectionSeed = 301, string Shape = "7x8x8");
        internal static readonly Lazy<Decision[]> Checked = new(Replay);

        static Decision[] Replay()
        {
            var v = RepairSource.Value.Values;
            var core = CoreFixture.Value.Control;
            int[] slot = [3, 16, 34, 41, 12, 32, 42, 44, 35, 36, 39, 45, 14, 17, 38, 40];
            using var reader = new StreamReader(SolverTables.Embedded("RankCoreMaps.csv"));
            int coreMaps = 0;
            var permutations = new List<int[]>();
            foreach (var line in reader.ReadToEnd().Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries))
            {
                var nums = line.Split(',').Select(int.Parse).ToArray();
                bool toCore = nums[0] == 0;
                var image = nums[1..17];
                var axes = nums[17..20];
                if (!image.Order().SequenceEqual((toCore ? Enumerable.Range(0, 16) : slot).Order()) ||
                   !axes.Order().SequenceEqual(new[] { 0, 1, 2 }))
                    throw new Exception("Invalid permutation");
                var ratios = nums[20..].Chunk(17).ToArray();
                for (int i = 0; i < 16; i++)
                {
                    if (ratios.Any(r => r[0] <= 0 || r[i + 1] == 0 || r[0] % 3 == 0 || r[i + 1] % 3 == 0) ||
                        ratios.Aggregate(1L, (t, r) => t * r[i + 1]) != ratios.Aggregate(1L, (t, r) => t * r[0]))
                        throw new Exception("Rescalings do not cancel");
                }
                for (int h = 0; h < 3; h++)
                {
                    var from = Enumerable.Range(0, 16).Select(j => slot.Select((t, k) => v[t * 48 + 16 * h + j] * ratios[h][k + 1]).ToArray()).ToArray();
                    var to = Enumerable.Range(0, toCore ? 8 : 16).Select(j => image.Select(t => (toCore ? core[t * 24 + 8 * axes[h] + j] : v[t * 48 + 16 * axes[h] + j]) * ratios[h][0]).ToArray()).ToArray();
                    foreach (int p in new[] { 0, 3 })
                        if (Rank(from, p) != 8 || Rank(to, p) != 8 || Rank(from.Concat(to), p) != 8)
                            throw new Exception($"Mismatch {nums[0]} axis {h} field {p}");
                }
                if (toCore)
                    coreMaps++;
                else
                    permutations.Add(image);
            }

            int Omit(int a, int b) => 65535 ^ (1 << Array.IndexOf(RepairBlock, a)) ^ (1 << Array.IndexOf(RepairBlock, b));
            if (coreMaps != 1 || permutations.Count != 128 || permutations.Select(p => p[0]).Distinct().Count() != 16)
                throw new InvalidDataException("Incomplete core maps");
            Dictionary<int, int> reps = [];
            foreach (int j in new[] { 1, 2 })
                foreach (var p in permutations)
                    reps.TryAdd(Omit(p[0], p[j]), Omit(slot[0], slot[j]));
            if (!reps.Keys.Order().SequenceEqual(OpenMasks))
                throw new InvalidDataException("Repair orbit mismatch");
            // Replay all masks independently even though only two representatives need work.
            return OpenMasks.Select(mask => Certify(mask, reps[mask], LocalTensor(v, new int[4096],
                RepairBlock.Where((_, i) => (mask & (1 << i)) != 0).ToArray()))).ToArray();
        }

        // A putative 13-dimensional pair span annihilates a common 20-plane in K.
        // In the 48-dimensional quotient its image has dimension at least five.
        // Wedging against the two annihilators gives nullity >= 2*5 - 6.
        static Decision Certify(int mask, int representative, int[] tensor)
        {
            for (int seed = 1; seed <= 9; seed++)
                foreach (int axis in new[] { 0, 1 })
                {
                    var res = Analyze(tensor, axis, axis == 0, seed);
                    if (res.Kernel.Rank != 258)
                        continue;
                    var v = TestMu(res.Maps);
                    if (v.Span != 48 || v.Nullity >= 4)
                        continue;
                    string hash = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(tensor.AsSpan())));
                    return new(mask, representative, hash, axis, seed, res.Kernel.Rank, v.Span, 1056 - v.Nullity, 1052);
                }
            throw new InvalidDataException($"Repair certificate failed for mask {mask}");
        }

        static int Rank(IEnumerable<int[]> rows, int mod)
        {
            var piv = new BigInteger[16][];
            int n = 0;
            foreach (var r in rows)
            {
                var x = Array.ConvertAll(r, a => (BigInteger)a);
                for (int i = 0; i < 16; i++)
                {
                    if (mod > 0)
                        x[i] %= mod;
                    if (x[i] == 0)
                        continue;
                    if (piv[i] == null)
                    {
                        piv[i] = x;
                        n++;
                        break;
                    }
                    var y = piv[i];
                    for (int j = 15; j >= i; j--)
                    {
                        x[j] = y[i] * x[j] - x[i] * y[j];
                        if (mod > 0)
                            x[j] %= mod;
                    }
                }
            }
            return n;
        }
        const int Prime = 3;
        static int SliceIndex(int h, int x, int y, int z) => h == 0 ? x * 256 + y * 16 + z : h == 1 ? z * 256 + x * 16 + y : y * 256 + z * 16 + x;
        static int[] ModeRows(int[] tensor, int axis)
        {
            int[]?[] pivots = new int[256][];
            List<int> rows = [];
            for (int i = 0; i < 16; i++)
            {
                int[] row = new int[256];
                for (int j = 0; j < row.Length; j++)
                    row[j] = tensor[SliceIndex(axis, i, j / 16, j % 16)] % Prime;
                for (int j = 0; j < row.Length; j++)
                {
                    long v = row[j];
                    if (v == 0)
                        continue;
                    if (pivots[j] is not { } other)
                    {
                        pivots[j] = row;
                        rows.Add(i);
                        break;
                    }
                    long u = other[j];
                    for (int k = j; k < row.Length; k++)
                        row[k] = (int)((row[k] * u - other[k] * v) % Prime);
                }
            }
            return rows.ToArray();
        }

        static int[][] ModeSupports(int[] tensor) =>
            [ModeRows(tensor, 0), ModeRows(tensor, 1), ModeRows(tensor, 2)];

        static (Basis Kernel, List<int[][]> Maps) Analyze(int[] tensor, int axis, bool reverse, int seed)
        {
            var axes = ModeSupports(tensor);
            if (axes.Any(x => x.Length != 8))
                throw new Exception("shape");
            int[] a = axes[axis], b = axes[(axis + 1) % 3], c = axes[(axis + 2) % 3];
            if (reverse)
                (b, c) = (c, b);
            int Index(int x, int y, int z) => reverse ? SliceIndex(axis, x, z, y) : SliceIndex(axis, x, y, z);
            int[,] p = new int[7, 8];
            long state = seed;
            for (int j = 0; j < 7; j++)
                for (int t = 0; t < 8; t++)
                {
                    state = state * 16807 % 2147483647;
                    p[j, t] = (int)(state % 101) - 50;
                }
            var cols = Enumerable.Range(0, 128).Where(q => BitOperations.PopCount((uint)q) == 3).ToArray();
            var rows = Enumerable.Range(0, 128).Where(q => BitOperations.PopCount((uint)q) == 4).ToArray();
            var entries = rows.Select(q => Enumerable.Range(0, 7).Where(j => (q & (1 << j)) != 0)
                .Select(j => (j, col: Array.IndexOf(cols, q ^ (1 << j)), sign: 1 - 2 * (BitOperations.PopCount((uint)(q & ((1 << j) - 1))) & 1))).ToArray()).ToArray();
            var kernel = new Basis(280);
            foreach (var row in entries)
                for (int z = 0; z < 8; z++)
                {
                    int[] eq = new int[280];
                    foreach (var (j, col, sign) in row)
                        for (int l = 0; l < 8; l++)
                            for (int t = 0; t < 8; t++)
                                eq[col * 8 + l] = (int)((eq[col * 8 + l] + (long)sign * p[j, t] * tensor[Index(a[t], b[l], c[z])]) % Prime);
                    kernel.Add(eq);
                }


            var maps = new List<int[][]>();
            foreach (var v in kernel.Kernel())
            {
                var slice = new int[35][];
                for (int i = 0; i < 35; i++)
                {
                    var e = slice[i] = new int[56];
                    foreach (var (j, col, sign) in entries[i])
                        for (int l = 0; l < 8; l++)
                            e[j * 8 + l] = sign * v[col * 8 + l];

                }
                maps.Add(slice);
            }
            return (kernel, maps);
        }
        static (int Nullity, int Span) TestMu(List<int[][]> maps, int salt = 301, int max = 6)
        {
            var basis = new Basis(56);
            foreach (var m in maps)
                foreach (var row in m)
                    basis.Add((int[])row.Clone());
            var keys = basis.Keys();
            int d = keys.Length, k = maps.Count, n = k * d;
            var span = new Ternary(n);
            var rng = new Random(salt);

            for (int t = 1; t <= max; t++)
            {
                int[] sample = Enumerable.Range(0, 35).Select(_ => rng.Next(3)).ToArray();
                var projected = maps.Select(m => keys.Select(i => m.Select((r, j) => r[i] * sample[j]).Sum() % 3).ToArray()).ToArray();
                int[] eq = new int[n];
                for (int i = 0; i < k; i++)
                    for (int j = 0; j < i; j++)
                    {
                        Array.Clear(eq);
                        for (int l = 0; l < d; l++)
                        {
                            eq[i * d + l] = projected[j][l];
                            eq[j * d + l] = -projected[i][l];
                        }
                        span.Add(eq);
                    }
            }
            return (n - span.Rank, d);
        }
        class Basis(int dim)
        {
            const int P = 3;
            readonly int[][] piv = new int[dim][];
            public int[] Keys() => Enumerable.Range(0, dim).Where(i => piv[i] != null).ToArray();
            public int Rank { get; private set; }
            public void Add(int[] row)
            {
                for (int i = 0; i < dim; i++)
                {
                    int v = (row[i] % P + P) % P;
                    if (v == 0)
                        continue;
                    if (piv[i] == null)
                    {
                        long inv = (long)BigInteger.ModPow(v, P - 2, P);
                        for (int j = i; j < dim; j++)
                            row[j] = (int)(row[j] * inv % P);
                        piv[i] = row;
                        Rank++;
                        return;
                    }
                    for (int j = i; j < dim; j++)
                        row[j] = (int)((row[j] - (long)v * piv[i][j]) % P);
                }
            }
            public IEnumerable<int[]> Kernel()
            {
                for (int j = 0; j < dim; j++)
                    if (piv[j] == null)
                    {
                        int[] v = new int[dim];
                        v[j] = 1;
                        for (int i = dim - 1; i >= 0; i--)
                            if (piv[i] != null)
                            {
                                long z = 0;
                                for (int k = i + 1; k < dim; k++)
                                    z -= (long)v[k] * piv[i][k];
                                v[i] = (int)(z % P);
                            }
                        yield return v;
                    }
            }
        }

    }
    sealed class Ternary(int n)
    {
        readonly int size = (n + 63) / 64;
        readonly ulong[][] piv = new ulong[n][];
        public int Rank { get; private set; }
        public bool Add(int[] row)
        {
            ulong[] a = new ulong[2 * size];
            for (int i = 0; i < n; i++)
            {
                int v = row[i] % 3;
                if (v == 0)
                    continue;
                a[2 * (i >> 6) + (v == 1 || v == -2 ? 0 : 1)] |= 1UL << i;
            }
            for (int w = 0; w < a.Length; w += 2)
                while ((a[w] | a[w + 1]) != 0)
                {
                    int bit = BitOperations.TrailingZeroCount(a[w] | a[w + 1]), col = w * 32 + bit;
                    bool pos = (a[w] & (1UL << bit)) != 0;
                    var b = piv[col];
                    if (b == null)
                    {
                        if (!pos)
                            for (int k = w; k < a.Length; k += 2)
                                (a[k], a[k + 1]) = (a[k + 1], a[k]);
                        piv[col] = a;
                        Rank++;
                        return true;
                    }
                    int sign = pos ? 1 : 0;
                    for (int k = w; k < a.Length; k += 2)
                    {
                        ulong u = a[k], v = a[k + 1], x = b[k + sign], y = b[k + 1 - sign];
                        ulong mask = ~(x | y), none = ~(u | v);
                        a[k] = (u & mask) | (x & none) | (v & y);
                        a[k + 1] = (v & mask) | (y & none) | (u & x);
                    }
                }
            return false;
        }
    }
}
