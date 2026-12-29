using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class RankGpu
{
    [LibraryImport("matrix_discovery", EntryPoint = "discover")]
    internal static unsafe partial int Discover(int p, int rank, int limit, int steps, int pairs, int count, int seeds,
        uint random, sbyte* x, sbyte* y, int* stats, out float ms);

    internal static unsafe void Discovery(string[] args)
    {
        string Option(string flag, string fallback) => Array.IndexOf(args, flag) is int i && i >= 0 ? args[i + 1] : fallback;
        int count = int.Parse(Option("--walks", "4096")), steps = int.Parse(Option("--steps", "96"));
        int size = int.Parse(Option("--batch", "512")), rounds = int.Parse(Option("--rounds", "12"));
        if (count is < 1 or > 65536 || steps < 1 || size is < 8 or > 65536 || rounds < 1)
            throw new ArgumentException();
        string dir = Option("--out", "results/discovery-audit/Gpu");
        Directory.CreateDirectory(dir);
        int runSeed = int.Parse(Option("--seed", "9421"));
        var rng = new Random(runSeed);
        var timer = Stopwatch.StartNew();
        using var log = new StreamWriter(Path.Combine(dir, "run.jsonl")) { AutoFlush = true };
        void Record(object data)
        {
            var line = JsonSerializer.Serialize(data);
            Console.WriteLine(line);
            log.WriteLine(line);
        }
        var target = Formulas.Target(4);
        static int Mod(int v, int p) => p == 0 ? v : (v % p + p) % p;
        static int Inv(int v, int p) => Enumerable.Range(1, p - 1).First(i => Mod(i * v, p) == 1);
        int Errors(int[] x, int p, int den = 1)
        {
            int errors = 0;
            for (int i = 0; i < 4096; i++)
            {
                int v = -target[i] * den * den * den;
                for (int t = 0; t < x.Length; t += 48)
                    v += x[t + i / 256] * x[t + 16 + i / 16 % 16] * x[t + 32 + i % 16];
                if (Mod(v, p) != 0)
                    errors++;
            }
            return errors;
        }
        void Verify(int[] x, int p, int den = 1)
        {
            if (Errors(x, p, den) != 0 || !HasProducts(x))
                throw new InvalidDataException($"Identity mismatch p={p} n={x.Length / 48} scale={den}");
        }
        var hits = new HashSet<string>();
        int[] binary = RankBinary.Read("upstream/schemes/schemes/known/alpha_tensor/factorizations_f2.npz", 4, 47);
        string knownBinary = Key(binary);
        void Check(int[] x, int p, int den = 1)
        {
            Verify(x, p, den);
            if (x.Length > 47 * 48)
                return;
            var key = Key(x);
            if (!hits.Add(p + "-" + key))
                return;
            bool obstructed = p == 2 && !RankBinary.Liftable(x, 4, out _, out _);
            if (obstructed && key == knownBinary)
                return;
            Program.Save(Path.Combine(dir, $"endpoint-{hits.Count}.json"), new { p, den, x, obstructed });
            if (obstructed)
                return;
            int[]? exact = p == 0 ? x.Select(t => t * (Scale / den)).ToArray() : LiftField(x, p, out _);
            if (exact == null)
                return;
            if (!Exact(exact))
                throw new InvalidDataException("Failed rational validation");
            var save = Path.Combine(dir, $"verified-{hits.Count}");
            Directory.CreateDirectory(save);
            File.Copy(DefaultSource, Path.Combine(save, "best.json"));
            SaveSolution(save, new Candidate(x.Length / 48, 0, 0, 0, 0, "discovery", 0, exact.Select(t => t / (double)Scale).ToArray()), exact);
            Record(new { verified = save });
        }
        static string Key(int[] x) => string.Concat(x.Chunk(48).Select(term => Convert.ToHexString(term.Select(v => (byte)v).ToArray())).Order(StringComparer.Ordinal));
        static int[] Sandwich(int[] x, int p, int a, int dst, int src)
        {
            var y = (int[])x.Clone();
            for (int t = 0; t < x.Length; t += 48)
                for (int h = 0; h < 4; h++)
                {
                    int l = t + 16 * a + 4 * dst + h, r = t + 16 * ((a + 2) % 3) + 4 * h + src;
                    y[l] = Mod(x[l] + x[l + 4 * (src - dst)], p);
                    y[r] = Mod(x[r] - x[r + dst - src], p);
                }
            return y;
        }
        using var seven = JsonDocument.Parse(File.ReadAllText("fixtures/rank7.json"));
        var terms = seven.RootElement[0].GetProperty("Terms").EnumerateArray().Select(t =>
            new[] { "U", "V", "W" }.SelectMany(k => t.GetProperty(k).Deserialize<int[]>()!).ToArray()).ToArray();
        var school = Enumerable.Range(0, 8).Select(i =>
        {
            int[] f = new int[12];
            int a = i / 4, b = i / 2 % 2, c = i % 2;
            f[a * 2 + b] = f[4 + b * 2 + c] = f[8 + c * 2 + a] = 1;
            return f;
        }).ToArray();
        int[] Product(int n)
        {
            List<int> x = [];
            if (n >= 56)
            {
                // The high bits of all three trace indices are complemented.
                for (int t = 0; t < 4; t++)
                    foreach (var v in n == 56 ? terms : school)
                    {
                        Kron(school[t], v);
                        Kron(school[7 - t], v);
                    }
            }
            else
                for (int t = 0; t < 7; t++)
                    foreach (var v in t < n - 49 ? school : terms)
                        Kron(terms[t], v);
            void Kron(int[] u, int[] v)
            {
                for (int a = 0; a < 3; a++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            x.Add(u[4 * a + i / 2 * 2 + j / 2] * v[4 * a + i % 2 * 2 + j % 2]);
            }
            return x.ToArray();
        }
        using var stream = SolverTables.Embedded("RankOrbitSeeds.json");
        using var doc = JsonDocument.Parse(stream);
        int[] dyadic = doc.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!;
        Verify(binary, 2);
        Verify(dyadic, 0, 16);
        Verify(Product(49), 0);
        if (RankBinary.Liftable(binary, 4, out _, out _) || !RankBinary.Liftable(Product(49).Select(t => t & 1).ToArray(), 4, out _, out _))
            throw new Exception("Hensel control");
        Check(binary, 2);
        var packed = RankBinary.Pack(binary);
        int baseFlips = 0, returns = 0;
        var watch = Stopwatch.StartNew();
        for (int i = 0; i < Math.Min(count, 512); i++)
        {
            var q = RankBinary.Excursion(packed, 7, steps, rng, out int f);
            baseFlips += f;
            if (q != null)
            {
                returns++;
                Check(RankBinary.Expand(q), 2);
            }
        }
        Record(new { cpuWalks = Math.Min(count, 512), baseFlips, returns, ms = watch.Elapsed.TotalMilliseconds });
        int[] Walk(int[][] seeds, int p, int den, int limit, bool pairs, string route, int length)
        {
            int n = seeds[0].Length / 48;
            foreach (var seed in seeds)
                Verify(seed, p, den);
            var x = seeds.SelectMany(f => f).Select(v => checked((sbyte)v)).ToArray();
            var y = new sbyte[count * 64 * 48];
            var stats = new int[count * 5];
            float ms;
            watch.Restart();
            fixed (sbyte* a = x, b = y)
            fixed (int* c = stats)
            {
                int rc = Discover(route == "ternary" ? -1 : p, n, limit, length, pairs ? 1 : 0, count, seeds.Length, (uint)rng.Next(), a, b, c, out ms);
                if (rc != 0)
                    throw new Exception($"GPU walk error {rc}");
            }
            double launch = watch.Elapsed.TotalMilliseconds;
            int minimum = 65, flips = 0, plus = 0, merges = 0, rejected = 0, checkedCount = 0, changed = 0, baseReturns = 0;
            int[] hist = new int[65];
            int BestScore(int[] v) => RankBinary.Obstructions(v, 4, out _, out _);
            var parentKeys = seeds.Select(Key).ToHashSet();
            var variants = new HashSet<string>();
            int[] winner = seeds[0];
            int best = int.MaxValue, scored = 0;
            List<int> scores = [];
            for (int i = 0; i < count; i++)
            {
                int offset = i * 5, k = stats[offset];
                minimum = Math.Min(k, minimum);
                hist[k]++;
                flips += stats[offset + 1];
                plus += stats[offset + 2];
                merges += stats[offset + 3];
                rejected += stats[offset + 4];
                if (k != n + stats[offset + 2] - stats[offset + 3] || k > limit)
                    throw new Exception("Walk accounting");
                if (k == n)
                    baseReturns++;
                bool inspect = i < 64 || k <= 47 || i % 97 == 0 || hist[k] == 1;
                if (!inspect)
                    continue;
                var v = Array.ConvertAll(y.AsSpan(i * 64 * 48, k * 48).ToArray(), v => (int)v);
                var key = Key(v);
                if (parentKeys.Contains(key))
                    continue;
                changed++;
                if (!variants.Add(key))
                    continue;
                checkedCount++;
                Check(v, p, den);
                if (pairs)
                    for (int t = 0; t < v.Length; t += 96)
                        for (int h = 0; h < 48; h++)
                            if (v[t + h] != v[t + 48 + (h ^ 10)])
                                throw new Exception("Involution failure");
                if (p == 2 && scored < 48)
                {
                    int score = BestScore(v);
                    scores.Add(score);
                    scored++;
                    if (score < best)
                    {
                        best = score;
                        winner = v;
                    }
                }
                else if (p != 2 && (winner == seeds[0] || v.Length <= winner.Length))
                    winner = v;
            }
            Record(new
            {
                route,
                p,
                den,
                n,
                limit,
                pairs,
                count,
                length,
                flips,
                plus,
                merges,
                rejected,
                minimum,
                baseReturns,
                hist = Enumerable.Range(1, 64).Where(i => hist[i] > 0).ToDictionary(i => i, i => hist[i]),
                changed,
                checkedCount,
                scores,
                ms,
                launch,
                wallMs = watch.Elapsed.TotalMilliseconds
            });
            return winner;
        }
        int startScore = RankBinary.Obstructions(binary, 4, out _, out _);
        Record(new { startScore });
        if (Option("--binary-alt", "") is { Length: > 0 } alt)
        {
            using var file = JsonDocument.Parse(File.ReadAllText(alt));
            int[][] variants = file.RootElement.GetProperty("seeds").Deserialize<int[][]>()!;
            if (variants.Length < 1 || variants.Select(Key).Distinct().Count() != variants.Length)
                throw new Exception("Repeated seeds");
            int Rank4(int[] v)
            {
                var basis = new int[4];
                int d = 0;
                for (int j = 0; j < 16; j += 4)
                {
                    int m = v[j] + 2 * v[j + 1] + 4 * v[j + 2] + 8 * v[j + 3];
                    for (int k = 0; k < 4; k++)
                        if ((m & (1 << k)) != 0)
                        {
                            if (basis[k] == 0)
                            {
                                basis[k] = m;
                                d++;
                                break;
                            }
                            m ^= basis[k];
                        }
                }
                return d;
            }
            // Sorting the three ranks per product permits even arbitrary
            // permutations of the legs when comparing rank signatures.
            string Signature(int[] v) => string.Join(",", v.Chunk(48).Select(term =>
                string.Concat(term.Chunk(16).Select(Rank4).Order())).Order(StringComparer.Ordinal));
            var original = Signature(binary);
            Record(new { alt, original, variants = variants.Length });
            foreach (var x in variants)
            {
                if (x.Length != 2256 || x.Any(t => (uint)t > 1))
                    throw new InvalidDataException("Binary layout");
                Verify(x, 2);
                int obstruction = RankBinary.Obstructions(x, 4, out int independent, out _);
                int[] common = Enumerable.Range(0, 3).Select(l => Rotate(binary, l).Chunk(48).Select(Key)
                    .Intersect(x.Chunk(48).Select(Key)).Count()).ToArray();
                var signature = Signature(x);
                Record(new { common, obstruction, independent, signature, changed = signature != original });
                Check(x, 2);
            }
            Walk(variants, 2, 1, 48, false, "alternate-short", steps);
            var pass = Walk(variants, 2, 1, 54, false, "alternate-high", steps);
            Walk([pass], 2, 1, 54, false, "alternate-syndrome", steps);
            Record(new { seconds = timer.Elapsed.TotalSeconds, uniqueLowRankFieldEndpoints = hits.Count, includesKnownBinary = true });
            return;
        }
        Walk([binary], 2, 1, 48, false, "short", steps);
        var survivor = Walk([binary], 2, 1, 54, false, "high", steps);
        Walk([survivor], 2, 1, 54, false, "syndrome", steps);
        Walk([Product(49)], 0, 1, 54, false, "ternary", steps);
        // A rank-one rescaling with 1/3 on one leg and 3 on another.
        var thirds = Product(49).Select((v, i) => v * ((i % 48 / 16) switch { 0 => 1, 1 => 9, _ => 3 })).ToArray();
        Walk([thirds], 0, 3, 54, false, "thirds", steps);
        foreach (int p in new[] { 0, 2, 3, 5, 7 })
        {
            foreach (int rank in new[] { 48, 49, 50, 52, 54, 56, 64 })
            {
                if (p == 2 && rank == 48)
                    continue;
                int den = rank == 48 && p == 0 ? 16 : 1;
                int inv = p > 0 && rank == 48 ? Inv(16, p) : 1;
                int[] seed = (rank == 48 ? dyadic : Product(rank)).Select(t => Mod(t * inv, p)).ToArray();
                bool paired = rank >= 56;
                int[][] parents = paired ? [seed] : [seed, Sandwich(seed, p, 0, 1, 0), Sandwich(seed, p, 1, 2, 3), Sandwich(seed, p, 2, 3, 0)];
                int[] end = Walk(parents, p, den, Math.Max(54, rank), paired, paired ? "involution" : "sandwich", steps);
                if (rank == 49)
                    Walk([end], p, den, 54, false, "meta", steps * 2);
            }
        }
        Projection();
        Record(new { seconds = timer.Elapsed.TotalSeconds, uniqueLowRankFieldEndpoints = hits.Count, includesKnownBinary = true });

        // Independent row reduction with pivoting and back substitution.
        // A nonzero defect leaves the unsatisfied rows as a residual.
        int Reduce(int[] x, int p, out int[] recovered)
        {
            int r = x.Length / 48, h = r + 16;
            var m = new int[256 * h];
            var piv = new List<int>();
            for (int i = 0; i < 256; i++)
            {
                for (int t = 0; t < r; t++)
                    m[h * i + t] = x[48 * t + 16 + i / 16] * x[48 * t + 32 + i % 16] % p;
                for (int j = 0; j < 16; j++)
                    m[h * i + r + j] = target[j * 256 + i];
            }
            recovered = (int[])x.Clone();
            int d = 0;
            for (int j = 0; j < h; j++)
            {
                int row = piv.Count, k = row;
                while (k < 256 && m[k * h + j] == 0)
                    k++;
                if (k == 256)
                    continue;
                int u = Inv(m[k * h + j], p);
                for (int t = 0; t < h; t++)
                    (m[row * h + t], m[k * h + t]) = (m[k * h + t], m[row * h + t]);
                for (int t = j; t < h; t++)
                    m[row * h + t] = m[row * h + t] * u % p;
                for (int b = j < r ? 0 : row + 1; b < 256; b++)
                {
                    if (b == row)
                        continue;
                    int v = m[b * h + j];
                    if (v == 0)
                        continue;
                    for (int t = j; t < h; t++)
                        m[b * h + t] = Mod(m[b * h + t] - v * m[row * h + t], p);
                }
                piv.Add(j);
                if (j >= r)
                    d++;
            }
            for (int i = 0; i < r; i++)
                Array.Clear(recovered, 48 * i, 16);
            for (int i = 0; i < piv.Count - d; i++)
                Array.Copy(m, i * h + r, recovered, 48 * piv[i], 16);
            return d;
        }

        static int[] Rotate(int[] x, int a)
        {
            int[] y = new int[x.Length];
            for (int t = 0; t < x.Length; t += 48)
                for (int l = 0; l < 3; l++)
                    Array.Copy(x, t + 16 * ((l + a) % 3), y, t + l * 16, 16);
            return y;
        }
        void Projection()
        {
            List<int[]> starts = CutSeeds().Select(c => c.Terms).ToList();
            if (Option("--extra", "") is { Length: > 0 } file)
                foreach (string row in File.ReadLines(file))
                {
                    var terms = row.Select(c => c - '0').ToArray();
                    if (terms.Length != 2256 || terms.Any(t => (uint)t > 2) || !HasProducts(terms))
                        throw new InvalidDataException("Bad ternary seed");
                    starts.Add(terms);
                }
            string checkpoint = Option("--checkpoint", "results/rank-5d-20261213-1410/search/checkpoint.json");
            if (File.Exists(checkpoint))
            {
                using var f = File.OpenRead(checkpoint);
                using var ck = JsonDocument.Parse(f);
                void Read(JsonElement e)
                {
                    if (e.ValueKind == JsonValueKind.Object)
                    {
                        if (e.TryGetProperty("Terms", out var ts) && e.TryGetProperty("P", out var prime) && prime.GetInt32() == 3
                           && ts.ValueKind == JsonValueKind.Array && ts.GetArrayLength() == 2256)
                            starts.Add(ts.Deserialize<int[]>()!);
                        foreach (var prop in e.EnumerateObject())
                            Read(prop.Value);
                    }
                    else if (e.ValueKind == JsonValueKind.Array && e.GetArrayLength() > 0 && e[0].ValueKind != JsonValueKind.Number)
                        foreach (var item in e.EnumerateArray())
                            Read(item);
                }
                Read(ck.RootElement);
            }
            starts = starts.DistinctBy(Key).ToList();
            Record(new { signedStarts = starts.Count, checkpoint = File.Exists(checkpoint) });
            foreach (int p in new[] { 3, 5, 101 })
            {
                double kernel = 0, transfer = 0;
                int checks = 0, solutions = 0;
                int[] Score(int[][] inputs, bool all = false)
                {
                    int n = inputs.Length, r = inputs[0].Length / 48;
                    var buf = new sbyte[n * r * 48];
                    var score = new int[n];
                    for (int i = 0; i < n; i++)
                        for (int h = 0; h < r * 48; h++)
                            buf[i * r * 48 + h] = checked((sbyte)inputs[i][h]);
                    var clock = Stopwatch.StartNew();
                    fixed (sbyte* a = buf)
                    fixed (int* z = score)
                    {
                        int rc = Discover(p, r, r, 0, 0, n, 1, 0, a, null, z, out float ms);
                        if (rc != 0)
                            throw new Exception($"GPU score error {rc}");
                        kernel += ms;
                    }
                    transfer += clock.Elapsed.TotalMilliseconds;
                    for (int i = 0; i < n; i++)
                        if (all || i < 2 || i == n - 1 || score[i] % 32 == 0 || score[i] / 32 == 0)
                        {
                            int d = Reduce(inputs[i], p, out var y);
                            if (d != score[i] % 32 || Errors(inputs[i], p) != score[i] / 32)
                                throw new Exception("Score disagreement");
                            checks++;
                            if (d == 0)
                            {
                                if (Errors(y, p) != 0)
                                    throw new Exception("Reconstruction error");
                                var v = y.Chunk(48).Where(t => HasProducts(t)).SelectMany(t => t).ToArray();
                                Check(v, p);
                                solutions++;
                            }
                        }
                    return score;
                }
                int[] exact = dyadic.Select(t => Mod(t * Inv(16, p), p)).ToArray();
                int[] bad = (int[])exact.Clone();
                bad[0] = (bad[0] + 1) % p;
                int[] duplicate = (int[])exact.Clone();
                Array.Copy(duplicate, 0, duplicate, 48, 48);
                int[] controls = Score([exact, bad, duplicate], true);
                if (controls[0] != 0 || controls[1] == 0 || controls[1] % 32 != 0 || controls[2] % 32 != 1)
                    throw new Exception("Defect controls");
                // Scale B by 3 in one term. The inverse 1/3 in the free A
                // exists at the two odd control primes greater than 3.
                int[] pole = (int[])exact.Clone();
                for (int i = 16; i < 32; i++)
                    pole[i] = 3 * pole[i] % p;
                if (Score([pole], true)[0] % 32 != (p == 3 ? 1 : 0))
                    throw new Exception("Denominator-three control");
                if (Score([exact[..2256]], true)[0] % 32 != 1)
                    throw new Exception("Deletion");
                // A rank-deficient pair matrix with no target columns in its span.
                if (Score([new int[2256]], true)[0] % 32 != 16)
                    throw new Exception("Empty span");
                var signed = starts.SelectMany(f => Enumerable.Range(0, 3).Select(a => Rotate(f.Select(v => v == 2 ? p - 1 : v).ToArray(), a))).ToArray();
                kernel = transfer = 0;
                checks = solutions = 0;
                var screen = signed.Chunk(4096).SelectMany(chunk => Score(chunk, true)).ToArray();
                Record(new
                {
                    p,
                    screened = screen.Length,
                    defects = screen.GroupBy(v => v % 32).ToDictionary(g => g.Key, g => g.Count()),
                    kernel,
                    transfer,
                    checks,
                    solutions
                });
                foreach (int r in new[] { 47, 46 })
                    foreach (bool span in new[] { false, true })
                    {
                        kernel = transfer = 0;
                        checks = solutions = 0;
                        int tested = 0;
                        var local = new Random(31415 + r + p + runSeed - 9421);
                        int[][] parents = Enumerable.Range(0, signed.Length).OrderBy(i => screen[i] % 32).Take(24).Select(i => signed[i][..(r * 48)]).ToArray();
                        int[] initial = Score(parents, true);
                        int minD = initial.Min(v => v % 32), minE = initial.Min(v => v / 32);
                        watch.Restart();
                        int[] scores = initial;
                        for (int j = 0; j < rounds; j++)
                        {
                            var candidates = new int[size][];
                            for (int i = 0; i < size; i++)
                            {
                                int[] src = parents[i % parents.Length];
                                var v = (int[])src.Clone();
                                int l = local.Next(3), a = local.Next(r) * 48 + 16 * l, b = local.Next(r) * 48 + 16 * l;
                                if (i >= Math.Min(parents.Length, size / 4))
                                {
                                    switch (local.Next(5))
                                    {
                                        case 0:
                                            Array.Copy(parents[local.Next(parents.Length)], b, v, a, 16);
                                            break;
                                        case 1:
                                            for (int h = 0; h < 16; h++)
                                                v[a + h] = (v[a + h] + v[b + h]) % p;
                                            break;
                                        case 2:
                                            Array.Copy(signed[local.Next(signed.Length)], b - 16 * l, v, a - 16 * l, 48);
                                            break;
                                        default:
                                            int t = a + local.Next(16);
                                            v[t] = Mod(v[t] + (local.Next(2) == 0 ? -1 : 1), p);
                                            break;
                                    }
                                    if (!HasProducts(v))
                                        v = src;
                                }
                                candidates[i] = v;
                            }
                            scores = Score(candidates);
                            tested += size;
                            var keep = Enumerable.Range(0, size).OrderBy(i => span ? (scores[i] % 32) * 4097 + scores[i] / 32 : scores[i] / 32)
                                .DistinctBy(i => Key(candidates[i])).Take(Math.Min(16, size / 4)).ToArray();
                            parents = keep.Select(i => candidates[i]).ToArray();
                            if (span && j % 3 == 2)
                            {
                                for (int i = 0; i < parents.Length; i++)
                                {
                                    Reduce(parents[i], p, out var recoded);
                                    if (i % 2 == 1 && HasProducts(recoded))
                                        parents[i] = recoded;
                                }
                            }
                            for (int i = 1; i < parents.Length; i++)
                                parents[i] = Rotate(parents[i], 1);
                        }
                        var final = Score(parents, true);
                        Record(new
                        {
                            p,
                            r,
                            span,
                            tested,
                            minD,
                            minE,
                            finalD = final.Min(v => v % 32),
                            finalE = final.Min(v => v / 32),
                            leaderD = final[0] % 32,
                            leaderE = final[0] / 32,
                            kernel,
                            transfer,
                            wall = watch.Elapsed.TotalMilliseconds,
                            checks,
                            solutions
                        });
                        Program.Save(Path.Combine(dir, $"search-{p}-{r}-{span}.json"), new { p, r, span, parents, final });
                    }
            }
        }
    }
}

