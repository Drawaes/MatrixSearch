using System.Security.Cryptography;

internal static partial class RankGpu
{
    internal static void ReplayRestrictions(string path) => Pencils.Replay(path);

    private static partial class Pencils
    {
        const string CodeHash = "EDDBB37E6D0D6FEFE0323AA1948CB9B23E5C8715D4E29DA262D3CA25D81D52E7";
        const string CoreHash = "D3C28933B375956EF1BD89AFA429BD25475A54D86C97EE85865DA04F27B8ED60";
        public static object FixedCoreProof() => new
        {
            residual = CoreHash,
            rank = 16,
            fields = new[]{new {p=3,lines=896260,kept=2229,peak=270,spanning=14},
                         new {p=5,lines=317886556,kept=12456,peak=1350,spanning=14}}
        };
        public static void CheckFixedCore(Stream stream)
        {
            if (Convert.ToHexString(SHA256.HashData(stream)) != CoreHash)
                throw new InvalidDataException("Replay the exterior rank certificates for the changed target.");
        }
        static readonly Lazy<Dictionary<(int, int), int[][]>> codeCounts = new(() =>
        {
            using var stream = SolverTables.Embedded("RankCore.json");
            CheckFixedCore(stream);
            return InputFile("RankCodes.csv", CodeHash).Split('\n').Select(row => row.Split(',').Select(int.Parse).ToArray())
                .GroupBy(a => (a[0], a[1])).ToDictionary(g => g.Key, g => g.Select(t => t[2..]).ToArray());
        });

        // A complement of the zero contractions embeds in a ternary code.
        // One weight distribution must fit all measured cumulative counts.
        // A censored minimum never supplies evidence above the kernel limit.
        static bool FitsCode(int[] scores, int d, int h, int limit, out string witness)
            => FitsCode(scores, d, h, limit, out witness, out _, out _);

        static bool FitsCode(int[] scores, int d, int h, int limit, out string witness, out int level, out int gap)
        {
            level = gap = 0;
            Span<int> counts = stackalloc int[5];
            counts.Clear();
            foreach (int v in scores)
                if ((v >> 16) <= limit)
                    counts[v >> 16]++;
            int size = 2 * counts[0] + 1, z = 0;
            for (int n = size; n > 1; n /= 3)
            {
                if (n % 3 != 0)
                    throw new InvalidDataException("Invalid ternary kernel");
                z++;
            }
            for (int i = 1; i <= limit; i++)
            {
                if (counts[i] % size != 0)
                    throw new InvalidDataException("Partial contraction coset");
                counts[i] = counts[i] / size + (i == 1 ? 0 : counts[i - 1]);
            }
            witness = "";
            if (!codeCounts.Value.TryGetValue((h, d - z), out var table))
                return true;
            foreach (var t in table)
            {
                int shortfall = 0;
                for (int i = 1; i <= limit; i++)
                {
                    int diff = t[i - 1] - counts[i];
                    if (diff > 0 && shortfall == 0)
                        level = Math.Max(level, i);
                    shortfall = Math.Max(shortfall, diff);
                }
                if (shortfall == 0)
                {
                    level = gap = 0;
                    return true;
                }
                gap = gap == 0 ? shortfall : Math.Min(gap, shortfall);
            }
            witness = $"{h}/{d - z}/" + string.Join('/', counts[1..(limit + 1)].ToArray());
            return false;
        }

        static int[] DecodeFactors(int[] tags, int[] left, int[] right)
        {
            var f = new int[360];
            for (int i = 0; i < tags.Length; i++)
                for (int j = 0; j < 8; j++)
                {
                    f[24 * i + j] = At(tags[i], j);
                    f[24 * i + 8 + j] = At(left[i], j);
                    f[24 * i + 16 + j] = At(right[i], j);
                }
            return f;
        }

        internal static void Replay(string path)
        {
            var cases = triples.Value.Cases.ToDictionary(x => x.Index);
            int tested = 0, basic = 0, kernels = 0, passed = 0;
            var seen = new HashSet<string>();
            using var output = new StreamWriter(path + ".gpu.csv");
            output.WriteLine("id,index,variant,code,minima");
            foreach (string line in File.ReadLines(path))
            {
                var p = line.Split(',');
                var item = cases[int.Parse(p[0])];
                int m = item.Map.Visible;
                int[] parts = p.Skip(4).Select(int.Parse).ToArray();
                var f = DecodeFactors(parts[..m], parts[m..(2 * m)], parts[(2 * m)..]);
                var target = Tensor(MapTerms(FieldControl(3), item.Map, false));
                if (!Tensor(f).AsSpan(0, 192).SequenceEqual(target.AsSpan(0, 192)))
                    throw new Exception("Wrong restriction");
                var key = string.Join('/', Enumerable.Range(0, m).Select(i =>
                    (uint)Normalize(Leg(f, i, 1)) << 16 | (uint)Normalize(Leg(f, i, 2))).Order());
                if (!seen.Add(p[0] + "/" + key))
                    throw new Exception("Duplicate replay");
                int[] scores = Screen(ContractInput(target, 3, m), f, 3, m);
                var dirs = contractions[1];
                int cap = 11 - m;
                // The scalar verifier greedily completes the chart. Map its
                // coordinates back to the production basis modulo solved rows.
                var basis = item.Map.Change[0];
                var other = basis.Take(3).ToList();
                foreach (int row in unit)
                    if (Reduce([.. other, row], new int[8]) > other.Count)
                        other.Add(row);
                int Quotient(int[] chart, int q)
                {
                    int v = Mul(q, chart[3..]), z = 0;
                    for (int i = 3; i < 8; i++)
                    {
                        int c = Dot(v, item.Map.Dual[0][i]);
                        z = Plus(z, Scaled(1 << (i - 3), c));
                    }
                    return Normalize(z);
                }
                var order = dirs.Select((v, i) => (v, i)).ToDictionary(a => Quotient(basis, a.v), a => a.i);
                var alt = other.ToArray();
                for (int j = 0; j < dirs.Length; j++)
                {
                    int val = scores[order[Quotient(alt, dirs[j])]] >> 16;
                    if (Math.Min(cap + 1, val) != Math.Min(cap + 1, p[3][j] - '0'))
                        throw new InvalidDataException($"GPU minimum mismatch {p[0]} {j}");
                }
                bool kernel = scores.Any(x => x < 65536);
                if (kernel)
                    kernels++;
                if (kernel || Reduce(dirs.Where((_, j) => (scores[j] >> 16) <= cap).ToArray(), new int[8]) == 5)
                    basic++;
                if (FitsCode(scores, 5, 15 - m, cap, out var why))
                    passed++;
                output.WriteLine($"{p[0]},{p[1]},{p[2]},{why},{string.Concat(scores.Select(v => Math.Min(cap + 1, v >> 16)))}");
                tested++;
            }
            Console.WriteLine($"GPU replay {tested} sets, {tested * 121} directions, {kernels} kernels, {basic} basic passes, {passed} code passes");
            if (tested != 9253 || basic != 1448 || kernels != 15 || passed != 0)
                throw new Exception("Retirement audit failed");
        }
    }
}
