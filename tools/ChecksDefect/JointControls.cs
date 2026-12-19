using System.Diagnostics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void PlantedJoint(int[] reference, int p, int n, int first)
        {
            int[] damaged = [.. reference], edits = new int[n];
            for (int h = 0; h < n; h++)
            {
                int axis = (first + h) % 3;
                int slot = 48 * (h * 5 + 1) + 16 * axis;
                int pos = Array.IndexOf(reference, 0, slot, 16);
                if (pos < 0) pos = slot + h;
                edits[h] = pos;
                damaged[pos] = (reference[pos] + 1 + (h + 1) * 17 % (p - 1)) % p;
            }
            var source = Inspect(Pack(damaged), null, [], p);
            var output = new byte[damaged.Length];
            int pivot = source.Support[0] >> 8;
            Require(SolveEdits(source, output, edits, pivot, p, new Random(n), out int errors) &&
                errors == 0 && Expand(output).SequenceEqual(reference), $"planted F{p}/{n}/{first}");
            Require(FieldResidual(Expand(output), p).All(v => v == 0), "independent planted verification");

            // An extra equation off all edited planes cannot be satisfied.
            int outside = Enumerable.Range(0, 4096).First(i =>
                edits.All(pos => ((i >> (8 - 4 * (pos % Width / 16))) & 15) != pos % 16));
            var perturbed = source with { Support = [.. source.Support, (outside << 8) | 1], Errors = source.Errors + 1 };
            Require(SolveEdits(perturbed, output, edits, pivot, p, new Random(n), out errors) &&
                errors == 1 && Expand(output).SequenceEqual(reference), "false joint closure");
        }

        private static void CheckJointMoves(int p, int rank)
        {
            var source = Inspect(Pack(SeedValues(p, rank)), null, [], p);
            var output = new byte[rank * Width];
            var rng = new Random(p + rank);
            for (int n = 4; n <= 6; n++)
            {
                int valid = 0;
                for (int trial = 0; trial < 32; trial++)
                {
                    if (!JointRecode(source, output, p, n, rng, out int errors)) continue;
                    int[] x = Expand(output);
                    Require(HasProducts(x) && x.All(v => v < p), "invalid joint factors");
                    Require(FieldResidual(x, p).Count(v => v != 0) == errors, "joint error prediction");
                    Require(Enumerable.Range(0, rank).Count(t =>
                        !output.AsSpan(t * Width, Width).SequenceEqual(source.Factors.AsSpan(t * Width, Width))) == n,
                        "joint support");
                    valid++;
                }
                Require(valid > 0, $"no F{p}/{rank} joint moves at width {n}");
            }
        }

        private static void CheckBridge(int[] reference, int p)
        {
            var d = new LiveDefect();
            var s = d.Pool(p, 47);
            int[] original = [.. reference];
            d.FromWalk(2, reference);
            Require(d.unsupportedWalks == 1 && s.WalkSamples == 0, "unsupported field");
            d.FromWalk(p, reference[..^Width]);
            int[] invalid = [.. reference];
            Array.Clear(invalid, 0, 16);
            d.FromWalk(p, invalid);
            invalid = [.. reference];
            invalid[1] += p;
            d.FromWalk(p, invalid);
            invalid[1] = (invalid[1] + 1) % p;
            d.FromWalk(p, invalid);
            Require(s.WalkInvalid == 4 && s.Seeds == 0 && s.RecentWalks.Count == 0, "invalid walk accepted");

            d.Seed(SeedValues(p, 47), p);
            d.Prefetch(p, 47, 123, 64);
            d.FromWalk(p, reference);
            Require(reference.SequenceEqual(original) && s.WalkDeletions == 3 && s.WalkEscapes == 3, "walk diversity");
            Require(s.Seeds == 7 && s.Pending.Count == 7, "walk seed count");
            var late = s.Pending.Skip(1).ToArray();
            Require(late.Count(e => e.Trap) == 3 &&
                late.Where(e => e.Trap).Select(e => string.Join(',', e.Support)).Distinct().Count() == 3,
                "distinct rank-one residuals");
            foreach (var e in late)
            {
                var f = Expand(e.Factors);
                Require(HasProducts(f) && Sparse(FieldResidual(f, p)).SequenceEqual(e.Support), "bridge support");
                Validate(e with { Defects = Enumerable.Range(0, 3).Select(a => RankSpanProjection.Axis(f, p, a)).ToArray() }, p);
            }

            var replay = Clone(d);
            int[] equivalent = [.. reference[Width..], .. reference[..Width]];
            int weight = p - 1;
            for (int i = 0; i < 16; i++)
            {
                equivalent[i] = equivalent[i] * weight % p;
                equivalent[16 + i] = equivalent[16 + i] * weight % p;
            }
            replay.FromWalk(p, equivalent);
            var restored = replay.Pool(p, 47);
            Require(restored.WalkRepeats == 1 && restored.Seeds == 7, "scaled and permuted replay");
            d.CpuStep(p, 47, 456, 64);
            d.FinishSelection();
            Require(s.Pending.SequenceEqual(late), "prefetch dropped late walk");
            d.CpuStep(p, 47, 457, 96);
            d.FinishSelection();
            Require(s.Pending.Count == 0 && s.Steps == 2 && s.JointTrials == 6, "bridge not consumed");

            var duplicate = new LiveDefect();
            var first = late.First(e => e.Trap);
            duplicate.Seed(Expand(first.Factors), p);
            var pool = duplicate.Pool(p, 47);
            Require(!QueueWalkSeed(pool, first) && pool.WalkSeedDuplicates == 1, "ordinary seed duplicated");
            duplicate.FromWalk(p, reference);
            Require(pool.Pending.Where(e => e.Trap).Select(TrapMask).Distinct().Count() == 4,
                "walk reused existing deletion support");
            var saturated = new LiveDefect();
            var q = saturated.Pool(p, 47);
            q.Pending.AddRange(Enumerable.Repeat(late[0], WalkPendingLimit - 1));
            saturated.FromWalk(p, reference);
            Require(q.WalkFull == 1 && q.Pending.Count == WalkPendingLimit - 1 && q.RecentWalks.Count == 0,
                "bridge displaced pending work");
            q.Pending.Clear();
            saturated.FromWalk(p, reference);
            // Invertible row shears of A and the inverse transpose on C
            // give further exact walks with genuinely different products.
            for (int row = 1; row < 4; row++)
            {
                int[] shear = [.. reference];
                for (int t = 0; t < shear.Length; t += Width)
                for (int i = 0; i < 4; i++)
                {
                    shear[t + i] = (reference[t + i] + reference[t + row * 4 + i]) % p;
                    int c = t + 32 + 4 * i;
                    shear[c + row] = Mod(reference[c + row] - reference[c], p);
                }
                saturated.FromWalk(p, shear);
            }
            Require(q.WalkDeletions == 12 && q.WalkEscapes == 12 && q.RecentWalks.Count == 4 &&
                q.Pending.Count == 24, "distinct walks or capacity retry lost");
            Require(q.Pending.Where(e => e.Trap).Select(TrapMask).Distinct().Count() == 12,
                "walks reused deletion support");
            foreach (var e in q.Pending)
            {
                var check = Inspect(e.Factors, e.Errors, [], p);
                Require(check.Support.SequenceEqual(e.Support) && check.ResidualRanks.SequenceEqual(e.ResidualRanks),
                    "walk deletion metadata");
            }
            Console.WriteLine($"F{p} bridge imported {s.WalkDeletions} distinct deletions and {s.WalkEscapes} escapes.");
        }

        private static void JointControls(bool benchmark)
        {
            using var file = JsonDocument.Parse(File.ReadAllText("src/RankOrbitSeeds.json"));
            int[] raw = file.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!;
            foreach (int p in new[] { 3, 5, 101 })
            {
                int inv = Reciprocal(16 % p, p);
                int[] reference = raw.Select(x => Mod(x * inv, p)).ToArray();
                for (int n = 4; n <= 6; n++)
                    for (int axis = 0; axis < 3; axis++) PlantedJoint(reference, p, n, axis);
                foreach (int rank in new[] { 46, 47 }) CheckJointMoves(p, rank);
                CheckBridge(reference, p);
                if (benchmark) MeasureJoint(reference, p);
            }
            Console.WriteLine("27 planted mixed-leg joint repairs and 27 off-support negatives passed.");
        }

        private static void MeasureJoint(int[] reference, int p)
        {
            var samples = new double[21];
            for (int i = 0; i < samples.Length; i++)
            {
                var instance = new LiveDefect();
                long start = Stopwatch.GetTimestamp();
                instance.FromWalk(p, reference);
                samples[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
            double bridge = samples.Order().ElementAt(10);
            var d = new LiveDefect();
            d.FromWalk(p, reference);
            var s = d.Pool(p, 47);
            var rng = new Random(4701);
            for (int i = 0; i < samples.Length; i++)
            {
                long start = Stopwatch.GetTimestamp();
                d.Prepare(s, 8192, rng);
                samples[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
            Console.WriteLine($"F{p} medians of 21, bridge {bridge:F3} ms, 8192 prepared in {samples.Order().ElementAt(10):F3} ms, " +
                $"joint moves {s.Joint4}/{s.Joint5}/{s.Joint6} of {s.JointTrials} trials with {s.JointGains} gains");
        }
    }
}
