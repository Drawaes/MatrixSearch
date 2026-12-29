using System.Text.Json;

internal static partial class RankGpu
{
    // Scalar exhaustive minimization from the full residual. Ties keep the
    // first increment, including zero, just as in the CUDA search.
    private static void CheckPairedLane(byte[] target, byte[] expected, byte[] original, int lane, int p, int sweeps, uint seed,
        int score, byte[]? locks = null, byte[]? weights = null, int reward = 0)
    {
        int terms = locks == null ? 15 : 47, width = terms * 48;
        int[] x = Array.ConvertAll(original[(width * lane)..(width * lane + width)], v => (int)v);
        int[] err = target.Zip(FieldImage(x, p), (a, b) => Mod(a - b, p)).ToArray();
        uint state = unchecked(seed + (uint)(lane / 2) * 2654435761U);
        for (int pass = 0; pass < sweeps; pass++)
        {
            state = unchecked(state * 1664525U + 1013904223U);
            int stride = new[] { 1, 2, 4, 7 }[(state >> 8) & 3];
            int[] order = Enumerable.Range(0, terms).Select(j => 48 * ((int)(state % (uint)terms) + stride * j) % width).ToArray();
            for (int k = 0; k < 3; k++)
            {
                int a = (k + pass + (int)(state % 3)) % 3, b = (a + 1) % 3, c = (a + 2) % 3;
                bool joint = terms == 47 || lane % 2 == 1;
                for (int g = 0; g < terms; g += joint ? 2 : 1)
                {
                    int one = order[g], two = joint && g < terms - 1 ? order[g + 1] : -1;
                    for (int i = 0; i < 16; i++)
                    {
                        int best = int.MaxValue, d = 0, e = 0;
                        int Try(int u, int v, bool apply)
                        {
                            int wrong = 0;
                            int[]? corner = reward > 0 && lane % 2 != 0 ? new int[16] : null;
                            for (int j = 0; j < 16; j++)
                                for (int h = 0; h < 16; h++)
                                {
                                    int idx = (i << (8 - 4 * a)) + (j << (8 - 4 * b)) + (h << (8 - 4 * c));
                                    int value = err[idx] - u * x[one + 16 * b + j] * x[one + 16 * c + h];
                                    if (two >= 0)
                                        value -= v * x[two + 16 * b + j] * x[two + 16 * c + h];
                                    int r = Mod(value, p);
                                    if (r != 0)
                                        wrong += lane % 2 == 1 && weights != null && pass < sweeps / 2 ? weights[idx] : 1;
                                    if (corner != null && j / 4 == i % 4 && h % 4 == i / 4)
                                        corner[(j % 4) * 4 + h / 4] = Mod(target[idx] - r, p);
                                    if (apply)
                                        err[idx] = r;
                                }
                            if (corner != null)
                            {
                                var basis = new ModularRows(4, p);
                                for (int t = 0; t < 16; t += 4)
                                    basis.Add(corner[t..(t + 4)]);
                                if (basis.Count == 4)
                                    wrong -= reward;
                            }
                            return wrong;
                        }
                        for (int u = 0; u < p; u++)
                            for (int v = 0; v < (two >= 0 ? p : 1); v++)
                            {
                                if (lane % 2 == 1 && locks != null && ((u != 0 && locks[one + a * 16 + i] != 0) || (v != 0 && locks[two + a * 16 + i] != 0)))
                                    continue;
                                int n = Try(u, v, false);
                                if (n < best)
                                {
                                    d = u;
                                    e = v;
                                    best = n;
                                }
                            }
                        Try(d, e, true);
                        int index = one + 16 * a + i;
                        x[index] = (x[index] + d) % p;
                        if (two >= 0)
                        {
                            index = two + 16 * a + i;
                            x[index] = (x[index] + e) % p;
                        }
                    }
                }
            }
        }
        if (score != err.Count(v => v != 0) || !x.Select(t => (byte)t).SequenceEqual(expected.AsSpan(width * lane, width).ToArray()))
            throw new Exception($"Paired CUDA mismatch lane {lane} prime {p}");
    }

    private static void TestPairedRepair()
    {
        Pencils.TestPolar();
        var rng = new Random(138214);
        foreach (int p in new[] { 3, 5 })
        {
            var f = CoreFixture.Value.Full;
            var point = FieldPoint(f, 4, p, out _) ?? throw new Exception("Control pole");
            var other = FieldPoint(Array.ConvertAll(f, x => x * p), 4 * p, p, out _);
            if (other == null || !point.SequenceEqual(other) || FieldResidual(point, p).Any(x => x != 0))
                throw new Exception("Invalid normalization");
            var broken = f.ToArray();
            broken[0] = 1;
            if (FieldPoint(broken, 4 * p, p, out _) != null)
                throw new Exception("Pole admitted");
            var altered = point.ToArray();
            for (int t = 0; t < altered.Length; t += 48)
                for (int i = 0; i < 16; i++)
                {
                    altered[t + i] = altered[t + i] * (1 + p) % (p * p);
                    altered[t + 16 + i] = Mod(altered[t + 16 + i] * (1 - p), p * p);
                }
            for (int a = 0; a < 3; a++)
                if (!NormalizeLift(altered, p, p * p, a).SequenceEqual(NormalizeLift(point, p, p * p, a)))
                    throw new Exception("Gauge drift");
            var base47 = point[..2256];
            var guard = LockBases(base47, p, rng, out _);
            if (guard.Sum(x => (int)x) != 48)
                throw new Exception("Bad basis lock");
            var bridged = base47.ToArray();
            byte[] mask47 = new byte[2256];
            if (!SeedBridge(bridged, p, rng, mask47, out int mode, out int rowIndex))
                throw new Exception("Bridge unavailable");
            var protectedSeed = Enumerable.Range(0, 4).SelectMany(_ => bridged.Select(v => (byte)v)).ToArray();
            var protectedCopy = protectedSeed.ToArray();
            var src47 = Array.ConvertAll(Formulas.Target(4), v => (byte)v);
            TestCorners(point, p, src47);
            if (p == 3)
                TestSupports(point);
            var weights = src47.Select(v => (byte)(1 + 4 * v)).ToArray();
            var bs = FullScores(src47, protectedSeed, p, 2, 274, mask47, weights);
            CheckPairedLane(src47, protectedSeed, protectedCopy, 1, p, 2, 274, bs[1], mask47, weights);
            BridgeLeak(FieldResidual(Array.ConvertAll(protectedSeed[2256..4512], v => (int)v), p), mode, rowIndex);
            guard = ExpandLocks(guard);
            var starts47 = Enumerable.Range(0, 8).SelectMany(_ => base47.Select(x => (byte)x)).ToArray();
            var copy = starts47.ToArray();
            var result = FullScores(src47, starts47, p, 2, 1582, guard, weights);
            for (int i = 0; i < 4; i++)
                CheckPairedLane(src47, starts47, copy, i, p, 2, 1582, result[i], guard, weights);
            if (!FullImage(new int[4096], p))
                throw new Exception("Missing target rank");
            int[] missing = Formulas.Target(4);
            for (int i = 0; i < 4096; i++)
                if ((i & 15) != 11)
                    missing[i] = 0;
            if (FullImage(missing, p))
                throw new Exception("Undetected missing slice");
            var known = point.ToArray();
            for (int a = 0; a < 3; a++)
            {
                int[] trial = known.ToArray();
                trial[a * 16] = (trial[a * 16] + 1) % p;
                if (CompleteAxis(trial, FieldResidual(trial, p), p, a) == null)
                    throw new Exception("Missed exact axis solve");
            }
            var control = point[(32 * 48)..];
            int[] fixedTerms = point[..(32 * 48)], active = control[..720];
            var before = FieldResidual([.. fixedTerms, .. active], p);
            ExchangeFixed(active, fixedTerms, rng);
            if (!FieldResidual([.. fixedTerms, .. active], p).SequenceEqual(before))
                throw new Exception("Exchange changed residual");
            var mobile = new int[16 * 48];
            for (int i = 0; i < 16; i++)
                for (int a = 0; a < 3; a++)
                    mobile[48 * i + 16 * a + i % 8] = 1;
            foreach (bool kernel in new[] { true, false })
            {
                var frozen = new int[32 * 48];
                for (int i = 0; i < 32; i++)
                    for (int a = 0; a < 3; a++)
                        frozen[48 * i + 16 * a + i % 8] = 1;
                var old = FieldResidual(frozen, p);
                if (!ShiftFixed(mobile, frozen, p, rng, kernel))
                    throw new Exception("Missing boundary move");
                var diff = FieldResidual(frozen, p);
                if (diff.SequenceEqual(old) || Enumerable.Range(0, 4096).Any(k => (k & 0x888) != 0 && diff[k] != old[k]))
                    throw new Exception("Boundary move left support");
            }
            var ops = MixAxes(rng, p);
            ChangeAxes(control, ops, p, false);
            var target = FieldImage(control, p);
            if (!target.SequenceEqual(TransformedTarget(point[..(32 * 48)], p, ops)))
                throw new Exception("Bad mixed target");
            var input = RepairSeeds(control, p, 32, rng, new int[16]);
            var forced = input[..720];
            int row = rng.Next(4096);
            ForceEntry(forced, row, target[row], p, rng);
            if (FieldImage(Array.ConvertAll(forced, v => (int)v), p)[row] != target[row])
                throw new Exception("Bad equation seed");
            var original = input.ToArray();
            var scores = RunPairs(target, input, p, 2, 71432);
            for (int i = 0; i < 32; i++)
            {
                int[] terms = Array.ConvertAll(input[(720 * i)..(720 * i + 720)], v => (int)v);
                if (FieldImage(terms, p).Zip(target).Count(pair => pair.First != pair.Second) != scores[i])
                    throw new Exception("GPU score");
                if (i < 4)
                    CheckPairedLane(target, input, original, i, p, 2, 71432, scores[i]);
            }
            var planted = FieldImage(Array.ConvertAll(input[..720], x => (int)x), p);
            Array.Copy(input, 0, input, 720, 720);
            if (RunPairs(planted, input, p, 3, 991)[1] != 0)
                throw new Exception("Lost planted modular identity");
            ChangeAxes(control, ops, p, true);
            if (!control.SequenceEqual(point[(32 * 48)..]))
                throw new Exception("Bad inverse");
            if (!SingleDefect(FieldResidual(point[..(47 * 48)], p), p))
                throw new Exception("Missed deletion");
        }
        var state = new Progress { Core = UpgradeCore(new CorePlan { AllocationVersion = 6, Arms = new CorePlan().Arms[..21] }) };
        for (int i = 0; i < 28; i++)
            RunCoreRound(state, 21, 227, i, 64);
        for (int j = 0; j < 20; j++)
            RunCoreRound(state, 22, 921, j, 64);
        for (int j = 0; j < 18; j++)
            RunCoreRound(state, 23, 111, j, 64);
        var plan = JsonSerializer.Deserialize<CorePlan>(JsonSerializer.Serialize(state.Core))!;
        ValidateCore(plan);
        if (plan.Arms[22].Starts == 0 || plan.Arms[21].Starts == 0)
            throw new Exception("No paired batches");
        Console.WriteLine($"F3/F5 guarded 47-term and paired CUDA scores, exhaustive CPU updates, planted solutions, gauge inverses, v6 restart and {plan.Arms[21].Starts} starts passed.");
    }
}
