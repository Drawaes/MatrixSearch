using System.Diagnostics;
using System.Numerics;
using System.Text.Json;

if (args is ["--budgets", var file, var countArg])
{
    Budgets(file, int.Parse(countArg));
    return;
}

if (args is ["--live", var path, var lanes, var iterations, ..])
{
    Live(path, int.Parse(lanes), int.Parse(iterations), args.Length > 4 ? args[4] : "tier",
        args.Length > 5 ? double.Parse(args[5]) : 1);
    return;
}

using var doc = JsonDocument.Parse(File.ReadAllBytes("src/RankOrbitSeeds.json"));
double[] source = doc.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!.Select(v => v / 16d).ToArray();
if (args is ["--smoke"])
{
    var batch = LiveComplexExplore.Start(source[..^48], null, 386, 4, 768);
    var scores = new LiveGpuComplex.Metrics[1];
    double gpu = new LiveGpuComplex.Batch(batch.Real, batch.Imaginary, 47, 1, 1e-9, [6.4e-9]).Run(2, scores);
    var check = Measure(batch.Real, batch.Imaginary, 0, batch.Real.Length, 6.4e-9);
    CheckScore(scores[0], check.Relative, check.Ratio);
    Console.WriteLine($"CUDA smoke {gpu:F3} ms");
    return;
}
var imag = new double[source.Length];
ExpectInvalid(() => new LiveGpuComplex.Batch(source, imag, 48, 1, 1e-7, [double.NaN]));
ExpectInvalid(() => new LiveGpuComplex.Batch(source, imag, 48, 1, 1e-7, []));
ExpectInvalid(() => LiveGpuComplex.Run(source, imag, 48, 1, 0, 0));
ExpectInvalid(() => LiveGpuComplex.Run(source, imag, 48, 2, 0, 1e-7));
ExpectInvalid(() => LiveGpuComplex.Run(source, source, 48, 1, 0, 1e-7));
ExpectInvalid(() => LiveGpuComplex.Run(new double[48], new double[48], 1, 1, 2, 1e-6));
imag[0] = double.NaN;
ExpectInvalid(() => LiveGpuComplex.Run(source, imag, 48, 1, 2, 1e-6));
foreach (int rank in new[] { 1, 46, 47, 48 })
{
    int n = rank * 48;
    const int count = 6;
    double ridge = rank == 47 ? 6.4e-9 : 1.56e-8;
    double[] re = new double[n * count + 1], im = new double[re.Length];
    var rng = new Random(788 + rank);
    for (int lane = 0; lane < count; lane++)
    {
        for (int j = 0; j < n; j++)
        {
            int k = lane * n + j;
            re[k] = lane switch
            {
                0 => source[j],
                1 or 2 => source[j] + .02 * (rng.NextDouble() - .5),
                _ => rng.NextDouble() - .5
            };
            im[k] = lane < 2 ? 0 : rng.NextDouble() * .08 - .04;
            if (lane == 3 && j % 48 < 16)
            {
                re[k] *= 7;
                im[k] *= 7;
            }
            if (lane == 3 && j % 48 >= 32)
            {
                re[k] = 0;
                im[k] = 0;
            }
        }
        if (lane >= 4 && rank > 1)
        {
            int pos = lane * n;
            Array.Copy(re, pos, re, pos + 48, 32);
            Array.Copy(im, pos, im, pos + 48, 32);
            if (lane == 5)
                im[pos + 48] += 1e-10;
        }
    }
    re[^1] = 121;
    im[^1] = -46;
    var a = (double[])re.Clone();
    var b = (double[])im.Clone();
    var metrics = new LiveGpuComplex.Metrics[count];
    double projection = new LiveGpuComplex.Batch(a, b, rank, count, ridge).Run(0, metrics);
    double maxCost = 0, maxDiff = 0;
    var costs = new double[count];
    for (int lane = 0; lane < count; lane++)
    {
        int t = n * lane;
        var cpu = LiveQR.Refine(re[t..(t + n)], im[t..(t + n)], 0, ridge);
        var expected = Measure(cpu.Real, cpu.Imaginary, 0, n, ridge);
        var gpu = Measure(a, b, t, n, ridge);
        CheckScore(metrics[lane], gpu.Relative, gpu.Ratio);
        costs[lane] = gpu.Cost;
        maxCost = Math.Max(maxCost, Math.Abs(expected.Cost - gpu.Cost));
        for (int j = 0; j < n; j++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(a[t + j] - cpu.Real[j]));
            maxDiff = Math.Max(maxDiff, Math.Abs(b[t + j] - cpu.Imaginary[j]));
        }
        if (!(Math.Abs(cpu.Relative - gpu.Relative) < 1e-10 && maxCost < 1e-9 && maxDiff < 1e-6))
            throw new Exception($"QR disagreement r{rank} lane={lane} expected={expected} actual={gpu} diff={maxDiff}");
    }
    double optimization = new LiveGpuComplex.Batch(re, im, rank, count, ridge).Run(16, metrics);
    int improved = 0;
    for (int lane = 0; lane < count; lane++)
    {
        int t = n * lane;
        var after = Measure(re, im, t, n, ridge);
        CheckScore(metrics[lane], after.Relative, after.Ratio);
        if (!(after.Cost <= costs[lane] + 1e-10))
            throw new Exception($"Objective regression r{rank} lane={lane}");
        if (after.Cost < costs[lane] - 1e-6)
            improved++;
        if (lane < 2 && im.AsSpan(t, n).ContainsAnyExcept(0d))
            throw new Exception("Imaginary contamination");
        if (lane >= 2 && !im.AsSpan(t, n).ContainsAnyExcept(0d))
            throw new Exception("Lost imaginary factors");
    }
    if (improved < 4 || re[^1] != 121 || im[^1] != -46)
        throw new Exception($"Bad batch r{rank}, improved={improved}");
    Console.WriteLine($"r{rank} lanes={count} QR objective diff={maxCost:E2} coefficient diff={maxDiff:E2} improved={improved} projection={projection:F3} optimize16={optimization:F3} ms");
}
CheckGradient();
CheckTiling();
CheckComplexIdentity();

static void CheckComplexIdentity()
{
    using var file = JsonDocument.Parse(File.ReadAllBytes("fixtures/laurent48.json"));
    int[] Read(string name) => file.RootElement.GetProperty(name).Deserialize<int[]>()!;
    var re = Read("Constant").Select(v => v / 4d).ToArray();
    var im = Read("Plus").Zip(Read("Minus"), (a, b) => (a - b) / 4d).ToArray();
    for (int j = 0; j < re.Length; j++)
        if (j % 48 >= 32)
            re[j] = im[j] = 0;
    LiveGpuComplex.Run(re, im, 48, 1, 0, 1e-12);
    var result = Measure(re, im, 0, re.Length, 1e-12);
    double projected = Measure(re, new double[re.Length], 0, re.Length, 1e-12).Relative;
    if (!(result.Relative < 1e-9 && projected > .1))
        throw new Exception("Complex formula recovery failed");
    Console.WriteLine($"s=i reconstructed C relative={result.Relative:E3} real projection={projected:E3}");
}

static void CheckTiling()
{
    const int lanes = 191, rank = 3, n = rank * 48;
    var random = new Random(607);
    double[] Draw() => Enumerable.Range(0, n * lanes).Select(_ => random.NextDouble() - .5).ToArray();
    var re = Draw();
    var im = Draw();
    double[] originalRe = [.. re], originalIm = [.. im];
    var metrics = new LiveGpuComplex.Metrics[lanes];
    var penalties = Enumerable.Range(0, lanes).Select(i => 1e-10 * (1 + (lanes - 1 - i) % 17)).ToArray();
    var batch = new LiveGpuComplex.Batch(re, im, rank, lanes, 1e-10, penalties);
    ExpectInvalid(() => batch.Run(65, new LiveGpuComplex.Metrics[1]));
    batch.Run(65, metrics);
    for (int i = 0; i < lanes; i++)
    {
        var result = Measure(re, im, i * n, n, penalties[i]);
        CheckScore(metrics[i], result.Relative, result.Ratio);
    }
    foreach (int lane in new[] { 0, 187, 188, 190 })
    {
        int offset = lane * n;
        var a = originalRe.AsSpan(offset, n).ToArray();
        var b = originalIm.AsSpan(offset, n).ToArray();
        LiveGpuComplex.Run(a, b, rank, 1, 64, penalties[lane]);
        LiveGpuComplex.Run(a, b, rank, 1, 1, penalties[lane]);
        if (!re.AsSpan(offset, n).SequenceEqual(a) || !im.AsSpan(offset, n).SequenceEqual(b))
            throw new Exception($"Ridge, tile or step boundary at lane {lane}");
    }
    Console.WriteLine("191 lanes x 65 steps agree with single-lane 64+1 replay.");
}

static void CheckGradient()
{
    const int rank = 47, n = 48 * rank;
    const double ridge = 1e-7, eps = 1e-5;
    var rng = new Random(32835);
    double[] Draw() => Enumerable.Range(0, n).Select(_ => rng.NextDouble() - .5).ToArray();
    double[] re = Draw(), im = Draw();
    for (int j = 0; j < n; j += 16)
    {
        double norm = 0;
        for (int k = j; k < j + 16; k++)
            norm += re[k] * re[k] + im[k] * im[k];
        norm = Math.Sqrt(norm);
        for (int k = j; k < j + 16; k++)
        {
            re[k] /= norm;
            im[k] /= norm;
        }
    }
    double[] a = [.. re], b = [.. im];
    LiveGpuComplex.Run(a, b, rank, 1, 1, ridge);
    // Recover the first search direction up to a common step size. The
    // normalized trial's radial component is its reciprocal pre-normalization length.
    double[] dr = new double[n], di = new double[n];
    for (int j = 0; j < n; j += 16)
    {
        if (j % 48 == 32)
            continue;
        double dot = 0;
        for (int k = j; k < j + 16; k++)
            dot += re[k] * a[k] + im[k] * b[k];
        for (int k = j; k < j + 16; k++)
        {
            dr[k] = a[k] / dot - re[k];
            di[k] = b[k] / dot - im[k];
        }
    }
    double Cost(double[] u, double[] v, double scale)
    {
        var x = re.Zip(u, (r, w) => r + scale * w).ToArray();
        var y = im.Zip(v, (r, w) => r + scale * w).ToArray();
        var fit = LiveQR.Refine(x, y, 0, ridge);
        return Measure(fit.Real, fit.Imaginary, 0, n, ridge).Cost;
    }
    double derivative = (Cost(dr, di, eps) - Cost(dr, di, -eps)) / (2 * eps);
    double length = dr.Sum(v => v * v) + di.Sum(v => v * v);
    if (!(derivative < 0 && length > 0))
        throw new Exception("No descent direction");
    double error = 0;
    for (int test = 0; test < 6; test++)
    {
        double[] u = Draw(), v = Draw();
        double projection = 0;
        for (int j = 0; j < n; j++)
            projection += u[j] * dr[j] + v[j] * di[j];
        double measured = (Cost(u, v, eps) - Cost(u, v, -eps)) / (2 * eps);
        error = Math.Max(error, Math.Abs(measured - derivative * projection / length));
    }
    if (!(error < 1e-6))
        throw new Exception($"Projected gradient mismatch {error}");
    Console.WriteLine($"Complex directional derivative max absolute error={error:E3}");
}

static void ExpectInvalid(Action test)
{
    try
    { test(); }
    catch (ArgumentException) { return; }
    throw new Exception("Accepted invalid inputs");
}

static void CheckScore(LiveGpuComplex.Metrics score, double relative, double norm)
{
    if (!(Math.Abs(score.Relative - relative) <= 1e-10 * Math.Max(1, relative) &&
          Math.Abs(score.NormRatio - norm) <= 1e-12 * Math.Max(1, norm)))
        throw new Exception($"GPU score {score} differs from replay {relative}, {norm}");
}

static void Budgets(string path, int count)
{
    using var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
    using var state = JsonDocument.Parse(stream);
    var leaders = state.RootElement.GetProperty("Live").GetProperty("Leaders");
    int[] caps = [64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096];
    foreach (int rank in new[] { 47, 46 })
        foreach (string mode in new[] { "tier", "mixed", "real", "wide" })
        {
            int[] indices = mode switch { "real" => [0, 1, 2, 3], "tier" => [4], "wide" => [9], _ => [4, 5, 6, 9, 7, 8] };
            int[] limits = indices.Select(i => mode == "wide" ? 65536 : caps[i]).ToArray();
            int n = 48 * rank;
            var rows = indices.Select(i => leaders[(47 - rank) * caps.Length + i]).ToArray();
            var parents = rows.Select(e => e.GetProperty("Factors").Deserialize<double[]>()!).ToArray();
            var initial = rows.Select(e => Math.Sqrt(e.GetProperty("Loss").GetDouble()) / 8).ToArray();
            var x = new double[n * count];
            var y = new double[n * count];
            var ridges = new double[count];
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = 4 }, lane =>
            {
                int donor = lane % indices.Length, cap = limits[donor];
                int variant = LiveGpuComplex.StartVariant(lane, indices.Length, mode == "tier");
                var start = LiveComplexExplore.Start(parents[donor], null, 22400 + rank + 83 * lane, variant, mode == "wide" ? cap : cap * 1.02);
                start.Real.CopyTo(x, lane * n);
                if (mode != "real")
                    start.Imaginary.CopyTo(y, lane * n);
                ridges[lane] = LiveGpuComplex.TierRidge(rank, cap, mode == "tier" ? 0 : lane / indices.Length);
            });
            Console.WriteLine($"r{rank} {mode} starts={count} caps={string.Join(',', limits)} parent={string.Join(',', initial.Select(z => z.ToString("G9")))}");
            foreach (int budget in new[] { 16, 64, 128 })
            {
                double[] a = [.. x], b = [.. y];
                var scores = new LiveGpuComplex.Metrics[count];
                var batch = new LiveGpuComplex.Batch(a, b, rank, count, ridges[0], ridges);
                var timer = Stopwatch.StartNew();
                double ms = batch.Run(budget, scores);
                double wall = timer.Elapsed.TotalMilliseconds;
                int[] eligible = new int[indices.Length], wins = new int[indices.Length];
                double[] best = Enumerable.Repeat(double.PositiveInfinity, indices.Length).ToArray();
                for (int lane = 0; lane < count; lane++)
                {
                    int donor = lane % indices.Length;
                    var result = Measure(a, b, lane * n, n, ridges[lane]);
                    CheckScore(scores[lane], result.Relative, result.Ratio);
                    // Production selects over all lanes for each active cap.
                    // Count individual wins only at the original donor's cap.
                    for (int group = 0; group < limits.Length; group++)
                        if (result.Ratio <= limits[group])
                            best[group] = Math.Min(best[group], result.Relative);
                    if (result.Ratio > limits[donor])
                        continue;
                    eligible[donor]++;
                    if (result.Relative < initial[donor])
                        wins[donor]++;
                }
                int improved = Enumerable.Range(0, limits.Length).Count(group => best[group] < initial[group]);
                Console.WriteLine($"  steps={budget} CUDA={ms:F2} wall={wall:F2} ms eligible={string.Join(',', eligible)} wins={string.Join(',', wins)} capWins={improved} best={string.Join(',', best.Select(z => z.ToString("G9")))}");
            }
        }
}

static (double Relative, double Ratio, double Cost) Measure(double[] re, double[] im, int offset, int n, double ridge)
{
    var tensor = new Complex[4096];
    double norm = 0, penalty = 0;
    var x = new Complex[n];
    for (int i = 0; i < n; i++)
        x[i] = new(re[offset + i], im[offset + i]);
    for (int t = 0; t < n; t += 48)
    {
        double product = 1;
        for (int j = t; j < t + 48; j += 16)
        {
            double leg = 0;
            for (int k = j; k < j + 16; k++)
                leg += x[k].Real * x[k].Real + x[k].Imaginary * x[k].Imaginary;
            product *= leg;
        }
        norm += Math.Sqrt(product);
        penalty += product;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                Complex ab = x[t + a] * x[t + 16 + b];
                for (int c = 0; c < 16; c++)
                    tensor[256 * a + 16 * b + c] += ab * x[t + 32 + c];
            }
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
                tensor[256 * (4 * i + j) + 16 * (4 * j + k) + 4 * k + i] -= Complex.One;
    double loss = tensor.Sum(z => z.Real * z.Real + z.Imaginary * z.Imaginary);
    return (Math.Sqrt(loss) / 8, norm / 8, loss + ridge * penalty);
}

static void Live(string path, int count, int steps, string mode, double startFactor)
{
    using var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
    using var state = JsonDocument.Parse(stream);
    var leaders = state.RootElement.GetProperty("Live").GetProperty("Leaders");
    foreach (int rank in new[] { 47, 46 })
    {
        int first = (47 - rank) * (leaders.GetArrayLength() / 2);
        var leader = leaders[4 + first];
        var parent = leader.GetProperty("Factors").Deserialize<double[]>()!;
        int n = 48 * rank;
        if (parent.Length != n)
            throw new Exception("Unexpected checkpoint layout");
        int[] caps = [64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096];
        int[] indices = mode switch
        {
            "tier" => [4],
            "mixed" => [4, 5, 6, 9],
            "wide" => [9],
            "real" => [0, 1, 2, 3],
            _ => throw new ArgumentException("Expected tier, mixed, wide or real.")
        };
        var parents = indices.Select(index => leaders[first + index].GetProperty("Factors").Deserialize<double[]>()!).ToArray();
        double ridge = mode switch { "wide" => 1e-10, "real" => 1e-6, _ => rank == 47 ? 6.4e-9 : 1.56e-8 };
        double[] re = new double[count * n], im = new double[count * n];
        // Warm the start generator before measuring host preparation.
        _ = LiveComplexExplore.Start(parent, null, 22400 + rank, 4, 768);
        var timer = Stopwatch.StartNew();
        for (int lane = 0; lane < count; lane++)
        {
            int donor = lane % indices.Length;
            int variant = mode == "tier" || lane % 2 == 0 ? 4 : (lane / 2) % 6;
            int cap = mode == "wide" ? 65536 : caps[indices[donor]];
            var start = LiveComplexExplore.Start(parents[donor], null, 22400 + rank + 83 * lane, variant, cap * startFactor);
            start.Real.CopyTo(re, lane * n);
            if (mode != "real")
                start.Imaginary.CopyTo(im, lane * n);
        }
        double prepare = timer.Elapsed.TotalMilliseconds;
        var a = (double[])re.Clone();
        var b = (double[])im.Clone();
        var cpu = LiveQR.Refine(re[..n], im[..n], 0, ridge);
        double qr = LiveGpuComplex.Run(a, b, rank, count, 0, ridge);
        if (Math.Abs(Measure(a, b, 0, n, ridge).Relative - cpu.Relative) > 1e-9)
            throw new Exception("Disagreement with CPU projection on checkpoint");
        timer.Restart();
        double ms = LiveGpuComplex.Run(re, im, rank, count, steps, ridge);
        double wall = timer.Elapsed.TotalMilliseconds;
        int improved = 0, eligible = 0, wins = 0, winner = -1;
        double best = double.PositiveInfinity, bounded = best;
        for (int lane = 0; lane < count; lane++)
        {
            int offset = n * lane;
            var projected = Measure(a, b, offset, n, ridge);
            var result = Measure(re, im, offset, n, ridge);
            if (mode == "real" && im.AsSpan(offset, n).ContainsAnyExcept(0d))
                throw new Exception("Lost real constraint");
            if (!(result.Cost <= projected.Cost + 1e-9))
                throw new Exception($"Loss regression in lane {lane}");
            if (result.Cost < projected.Cost)
                improved++;
            best = Math.Min(best, result.Relative);
            int index = indices[lane % indices.Length];
            if (result.Ratio <= (mode == "wide" ? 65536 : caps[index]))
            {
                eligible++;
                if (result.Relative < bounded)
                    (bounded, winner) = (result.Relative, lane);
                if (result.Relative < Math.Sqrt(leaders[first + index].GetProperty("Loss").GetDouble()) / 8)
                    wins++;
            }
        }
        Console.WriteLine($"r{rank} mode={mode} startFactor={startFactor} lanes={count} steps={steps} ridge={ridge:G} improved={improved} best={best:G10} eligible={eligible} belowParent={wins} bounded={bounded:G10} prepare={prepare:F2} projection={qr:F2} optimize={ms:F2} wall={wall:F2} ms");
        if (mode != "tier" || winner < 0)
            continue;
        int pos = n * winner, seed = 22400 + rank + 83 * winner;
        var recovered = LiveComplexExplore.Recover(re[pos..(pos + n)], im[pos..(pos + n)], seed);
        var verified = Measure(recovered.Real, recovered.Imaginary, 0, n, ridge);
        var real = Measure(recovered.Real, new double[n], 0, n, ridge);
        if (!(Math.Abs(verified.Relative - bounded) < 2e-11 && Math.Abs(verified.Relative - recovered.Relative) < 2e-11))
            throw new Exception("Independent complex gauge replay failed");
        Console.WriteLine($"r{rank} round={leader.GetProperty("Round")} seed={seed} parent={Math.Sqrt(leader.GetProperty("Loss").GetDouble()) / 8:G12} complex={verified.Relative:G12} norm={verified.Ratio:F6} projected={real.Relative:G12} projectedNorm={real.Ratio:F6} proof={recovered.Proof != null}");
    }
}
