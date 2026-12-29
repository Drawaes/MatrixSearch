using System.Numerics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

internal static partial class RankGpu
{
    [LibraryImport("matrix_core", EntryPoint = "core_deficient_v2")]
    private static unsafe partial int DeficientKernel(float* starts, float* target, float* scores, int count,
        int sweeps, sbyte* locks, float* parent, uint seed, int guided, int visible);

    internal sealed record DeficientSeed(int Profile, int Loss, float[] Values);
    internal sealed record DeficientStats(int Cursor = 0, long Passes = 0, int Errors = 513, int OriginalErrors = 513,
        long Hits = 0, long Lifts = 0, int Depth = 0, long Warm = 0, long TwoSliceFits = 0, long Checked = 0,
        long GuidedStarts = 0, long Tilted = 0, long Transferred = 0, long Compared = 0, long GuidedBetter = 0, long FreshBetter = 0, long[]? ByVisible = null, DeficientSeed?[]? Pool = null, string? Schedule = null);

    private static partial class Pencils
    {
        sealed record Pattern(int Case, int Axis, int[][] Change, int[][] Dual, int Left, int Right,
            int[] Counts, int Visible);
        sealed record Schedule(Pattern[] Work, string Digest, int[] Counts, long Rejected, long Projected, int Covered);
        static readonly Lazy<Schedule> schedule = new(BuildSchedule);

        static string InputFile(string name, string expected)
        {
            using var reader = new StreamReader(SolverTables.Embedded(name));
            var text = reader.ReadToEnd().Replace("\r", "").TrimEnd();
            if (Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text))) != expected)
                throw new InvalidDataException($"Pencil audit inputs changed: {name}");
            return text;
        }

        static int[] Complete(int[] start)
        {
            var piv = new int[8];
            if (Reduce(start, piv) != start.Length)
                throw new InvalidDataException("Dependent pencil chart");
            return [.. start, .. unit.Where((_, i) => piv[i] == 0)];
        }

        // Enumerate subspaces by unique reduced echelon matrices in the
        // observed kernel. A cancellation can make this kernel strictly larger
        // than the annihilator of the visible terms.
        static IEnumerable<int[]> Annihilators(int[] kernel, int d)
        {
            int n = kernel.Length;
            for (int mask = 0; mask < 1 << n; mask++)
            {
                if (BitOperations.PopCount((uint)mask) != d)
                    continue;
                var piv = Enumerable.Range(0, n).Where(i => (mask >> i & 1) != 0).ToArray();
                var cells = (from i in Enumerable.Range(0, d)
                             from j in Enumerable.Range(0, n)
                             where j > piv[i] && (mask >> j & 1) == 0
                             select (i, j)).ToArray();
                int count = 1;
                foreach (var _ in cells)
                    count = checked(count * 3);
                for (int code = 0; code < count; code++)
                {
                    int[] basis = piv.Select(j => kernel[j]).ToArray();
                    int x = code;
                    foreach (var (i, j) in cells)
                    {
                        if (x % 3 != 0)
                            basis[i] = Plus(basis[i], x % 3 == 1 ? kernel[j] : Neg(kernel[j]));
                        x /= 3;
                    }
                    yield return basis;
                }
            }
        }

        static int[][] Contract(int[] tensor, int axis, int[] change)
        {
            int Slice(int a, int b, int c) => tensor[axis == 0 ? 64 * a + 8 * b + c : axis == 1 ? 64 * c + 8 * a + b : 64 * b + 8 * c + a];
            return change.Select(v => Enumerable.Range(0, 8).Select(i => Encode(Enumerable.Range(0, 8).Select(j =>
                Enumerable.Range(0, 8).Sum(k => At(v, k) * Slice(k, i, j)) % 3).ToArray())).ToArray()).ToArray();
        }

        static IEnumerable<int[]> Multiplicities(int[] ranks, int m)
        {
            for (int a = 0; a <= m - ranks[0]; a++)
                for (int b = 0; b <= m - ranks[1]; b++)
                    for (int c = 0; c <= m - ranks[2]; c++)
                    {
                        int d = m - a - b - c;
                        if (d >= 0 && d <= m - ranks[3])
                            yield return [a, b, c, d];
                    }
        }

        // On the visible annihilator only hidden products contribute. Both
        // restrictions must come from the same hidden first-factor space.
        static bool HiddenPossible(int[][] slices, int[] left, int[] right, int m)
        {
            var projected = new List<int>();
            bool Check(int[] rows, int[][] matrices)
            {
                if (rows.Length == 0)
                    return true;
                int[][] block = matrices.Select(mat => rows.Select(v => Mul(v, mat))
                    .Concat(new int[8 - rows.Length]).ToArray()).ToArray();
                for (int i = 0; i < rows.Length; i++)
                    for (int j = 0; j < 8; j++)
                        projected.Add(Encode(block.Select(t => At(t[i], j)).ToArray()));
                if (Reduce(block.SelectMany(t => t).ToArray(), new int[8]) > 15 - m)
                    return false;
                return m < 8 || Filter(block.Select(Transpose).ToArray(), 0).Pass && Wedge(block) <= 70;
            }
            return Check(left, slices) && Check(right, slices.Select(Transpose).ToArray()) &&
                Reduce(projected.ToArray(), new int[8]) <= 15 - m;
        }

        static Schedule BuildSchedule()
        {
            InputFile("RankCore.json", "2C8A0CD378E783F640431E40F830D6F254D36EEB707C51D788BC4C92A9635E98");
            InputFile("RankCoreMaps.csv", "B51BC7C0BC68B1818A66458ADAC873E76E9FAD8A0DD1F7C86DA88A03098D3351");
            InputFile("RankPencils.csv", "AC7419A480153A4ED5C161D5A791CE114B994A7A7EC3F513E8989D47D56AD6CA");
            var lines = InputFile("RankDeficient.csv", "05CAE7E2CE607DA1B0C201916E661B463E8A0CF8EDCFEBC53B4D0B7868324FF3").Split('\n');
            int[] target = FieldTarget(3);
            var buckets = new List<List<Pattern>>();
            int weight = 0;
            long rejected = 0, projected = 0;
            foreach (var line in lines)
            {
                string[] parts = line.Split(',');
                int axis = int.Parse(parts[0]);
                weight += int.Parse(parts[3]);
                int Read(int j) => Encode(parts[j].Select(ch => ch - '0').ToArray());
                var change = Complete([Read(1), Read(2)]);
                int[][] s = Contract(target, axis, change);
                int[][] pencil = [s[0], s[1], s[0].Zip(s[1], Plus).ToArray(), s[0].Zip(s[1], (u, v) => Plus(u, Neg(v))).ToArray()];
                var ranks = pencil.Select(mat => Reduce(mat, new int[8])).ToArray();
                int[] left = Null([.. Transpose(s[0]), .. Transpose(s[1])]), right = Null([.. s[0], .. s[1]]);
                int l = 8 - left.Length, r = 8 - right.Length;
                if (l == 8 || r == 8)
                    throw new InvalidDataException("Expected two deficient modes");
                var bucket = new List<Pattern>();
                for (int m = Math.Max(Math.Max(l, r), (ranks.Sum() + 2) / 3); m <= 8; m++)
                    for (int x = l; x <= m; x++)
                        for (int y = r; y <= m; y++)
                        {
                            if (x == m && y != r || y == m && x != l)
                                continue;
                            // Sylvester's inequality on X diag(lambda) Y^T.
                            var types = Multiplicities(ranks, m).Where(v => Enumerable.Range(0, 4)
                                .All(i => ranks[i] >= x + y - m - v[i])).ToArray();
                            if (types.Length == 0)
                                continue;
                            foreach (var a in Annihilators(left, 8 - x))
                                foreach (var b in Annihilators(right, 8 - y))
                                {
                                    projected++;
                                    if (!HiddenPossible(s[2..], a, b, m))
                                    {
                                        rejected += types.Length;
                                        continue;
                                    }
                                    int[][] basis = [change, Complete(a), Complete(b)];
                                    int[][] dual = basis.Select(Inverse).ToArray();
                                    foreach (var v in types)
                                        bucket.Add(new(buckets.Count, axis, basis, dual, 8 - x, 8 - y, v, m));
                                }
                        }
                buckets.Add(bucket);
            }
            if (weight != 10763 || buckets.Count != 236)
                throw new InvalidDataException("Incomplete pencil catalogue");
            // Round robin across cases before starting another profile in a large case.
            var work = buckets.SelectMany(b => b.Select((p, i) => (p, i))).OrderBy(t => t.i).Select(t => t.p).ToArray();
            if (work.Length == 0)
                throw new InvalidDataException("Empty deficient schedule");
            string key = string.Join("\n", work.Select(p => $"{p.Case}/{p.Left}/{p.Right}/" + string.Join(',', p.Counts.Concat(p.Change.SelectMany(v => v)))));
            return new(work, Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(key))),
                Enumerable.Range(0, 9).Select(m => work.Count(p => p.Visible == m)).ToArray(), rejected, projected,
                buckets.Count(b => b.Count != 0));
        }

        static sbyte[] Locks(Pattern p)
        {
            var mask = Enumerable.Repeat((sbyte)-1, 360).ToArray();
            int t = 0;
            // Projective coordinates which vanish on S0, S1, S0+S1, S0-S1.
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < p.Counts[i]; j++, t++)
                {
                    mask[24 * t] = (sbyte)(i == 0 ? 0 : 1);
                    mask[24 * t + 1] = (sbyte)(i == 1 ? 0 : i == 2 ? 2 : 1);
                    Array.Clear(mask, 24 * t + 8, p.Left);
                    Array.Clear(mask, 24 * t + 16, p.Right);
                }
            if (t != p.Visible)
                throw new InvalidDataException("Invalid multiplicities");
            for (; t < 15; t++)
                mask[24 * t] = mask[24 * t + 1] = 0;
            return mask;
        }

        static int[] MapTerms(int[] values, Pattern p, bool reverse)
        {
            var result = new int[values.Length];
            for (int t = 0; t < values.Length; t += 24)
                for (int a = 0; a < 3; a++)
                {
                    int src = t + 8 * (reverse ? a : (p.Axis + a) % 3);
                    int dst = t + 8 * (reverse ? (p.Axis + a) % 3 : a);
                    int v = Encode(values[src..(src + 8)]);
                    if (reverse)
                        v = Mul(v, p.Dual[a]);
                    for (int i = 0; i < 8; i++)
                        result[dst + i] = reverse ? At(v, i) : Dot(p.Change[a][i], v);
                }
            return result;
        }

        static float[] Tensor(int[] values)
        {
            float[] target = new float[512];
            for (int n = 0; n < 512; n++)
            {
                int s = 0;
                for (int j = 0; j < values.Length; j += 24)
                    s += values[j + n / 64] * values[j + 8 + n / 8 % 8] * values[j + 16 + n % 8];
                target[n] = s % 3;
            }
            return target;
        }

        static unsafe float[] RunMasked(float[] target, sbyte[] locks, float[]? parent, float[] scores, uint seed, int sweeps,
            int? guided = null, int visible = 0)
        {
            if (target.Length != 512 || locks.Length != 360 || parent != null && parent.Length != 360)
                throw new ArgumentException("Bad deficient chart buffers");
            var terms = GC.AllocateUninitializedArray<float>(scores.Length * 360);
            fixed (float* f = terms, y = target, c = scores, w = parent)
            fixed (sbyte* z = locks)
            {
                int rc = DeficientKernel(f, y, c, scores.Length, sweeps, z, w, seed, guided ?? scores.Length / 2, visible);
                if (rc != 0)
                    throw new InvalidOperationException($"Deficient CUDA search failed ({rc})");
            }
            return terms;
        }

        static int[] CheckLane(float[] terms, int i, sbyte[] mask, float[] target, float expected, out int pencilErrors)
        {
            var f = new int[360];
            for (int j = 0; j < 360; j++)
            {
                float x = terms[i * 360 + j];
                if (x is < 0 or > 2 || x != (int)x || mask[j] >= 0 && x != mask[j])
                    throw new InvalidOperationException("CUDA pencil mask violation");
                f[j] = (int)x;
            }
            if (f.Chunk(8).Any(leg => leg.All(v => v == 0)))
                throw new InvalidOperationException("Empty pencil leg");
            int loss = 0;
            pencilErrors = 0;
            var actual = Tensor(f);
            for (int j = 0; j < 512; j++)
                if (actual[j] != target[j])
                {
                    loss++;
                    if (j < 128)
                        pencilErrors++;
                }
            if (loss != expected)
                throw new InvalidOperationException("CUDA pencil score mismatch");
            return f;
        }

        // Minimum-cost assignment of the parent's terms to the fixed slots.
        // Over F3 multiplying two legs by -1 preserves the product.
        static float[] Align(int[] source, Pattern p, sbyte[] mask)
        {
            var f = MapTerms(source, p, false);
            int[,] cost = new int[16, 16], scale = new int[16, 16];
            for (int i = 1; i <= 15; i++)
                for (int j = 1; j <= 15; j++)
                {
                    cost[i, j] = 100;
                    for (int sign = 1; sign <= 2; sign++)
                    {
                        int changes = 0;
                        for (int k = 0; k < 24; k++)
                        {
                            int fixedValue = mask[24 * (i - 1) + k];
                            if (fixedValue >= 0 && fixedValue != f[24 * (j - 1) + k] * (k < 16 ? sign : 1) % 3)
                                changes += k < 2 ? 3 : 1;
                        }
                        if (changes < cost[i, j])
                        {
                            cost[i, j] = changes;
                            scale[i, j] = sign;
                        }
                    }
                }
            int[] u = new int[16], v = new int[16], row = new int[16], path = new int[16];
            for (int i = 1; i <= 15; i++)
            {
                row[0] = i;
                int column = 0;
                var slack = Enumerable.Repeat(10000, 16).ToArray();
                var used = new bool[16];
                do
                {
                    used[column] = true;
                    int r = row[column], delta = 10000, next = 0;
                    for (int j = 1; j <= 15; j++)
                        if (!used[j])
                        {
                            int d = cost[r, j] - u[r] - v[j];
                            if (d < slack[j])
                            {
                                slack[j] = d;
                                path[j] = column;
                            }
                            if (slack[j] < delta)
                            {
                                delta = slack[j];
                                next = j;
                            }
                        }
                    for (int j = 0; j <= 15; j++)
                        if (used[j])
                        {
                            u[row[j]] += delta;
                            v[j] -= delta;
                        }
                        else
                            slack[j] -= delta;
                    column = next;
                } while (row[column] != 0);
                do
                {
                    int prev = path[column];
                    row[column] = row[prev];
                    column = prev;
                } while (column != 0);
            }
            var aligned = new float[360];
            for (int j = 1; j <= 15; j++)
                for (int k = 0; k < 24; k++)
                    aligned[24 * (row[j] - 1) + k] = f[24 * (j - 1) + k] * (k < 16 ? scale[row[j], j] : 1) % 3;
            return aligned;
        }

        internal static int[]? DeficientRound(ref CorePlan plan, ref CoreArm arm, Random rng, int count)
        {
            var list = schedule.Value;
            var old = plan.Deficient ?? new();
            int i = old.Cursor;
            var p = list.Work[i];
            var locks = Locks(p);
            var target = Tensor(MapTerms(FieldControl(3), p, false));
            var pool = old.Pool?.ToArray() ?? new DeficientSeed?[512];
            // Bounded cache keyed by exact profile, with a separate slot for each
            // of the first cases so long cycles do not evict every warm start.
            int slot = i < 236 ? i : 236 + i % 276;
            var prior = pool[slot]?.Profile == i ? pool[slot] : null;
            float[] scores = new float[count];
            var parent = prior?.Values;
            if (parent == null)
            {
                var sources = (plan.Blocks?.Pool ?? []).Where(t => t.P == 3 && !KeepsOriginal(t.Values, 3))
                    .OrderBy(t => t.Errors).Take(8).ToArray();
                if (sources.Length > 0)
                    parent = Align(sources[rng.Next(sources.Length)].Values, p, locks);
            }
            // Preserve regular equal-size comparisons. Only those comparisons
            // can shift the mix, and a fresh arm always remains available.
            bool tilt = parent != null && count >= 64 && old.Compared >= 512 && old.GuidedBetter > .95 * old.Compared && arm.Visits % 16 != 0;
            int split = tilt ? count - count / 8 : count / 2;
            var terms = RunMasked(target, locks, parent, scores, (uint)rng.Next(), old.Passes % 3 == 2 ? 32 : 16, split);
            int original = old.OriginalErrors, best = old.Errors, checkedLanes = 0, exactSlices = 0;
            int hits = 0, lifts = 0, depth = old.Depth;
            int[]? proof = null;
            bool compare = !tilt && parent != null && count >= 2 && count % 2 == 0;
            float guided = compare ? scores[..(count / 2)].Min() : 0, fresh = compare ? scores[(count / 2)..].Min() : 0;
            if (guided > 512 || fresh > 512)
                throw new InvalidOperationException("Missing deficient finalists");
            foreach (int j in Enumerable.Range(0, count).Where(k => scores[k] <= 512))
            {
                int[] f = CheckLane(terms, j, locks, target, scores[j], out int wrong);
                checkedLanes++;
                if (wrong == 0)
                    exactSlices++;
                int[] full = MapTerms(f, p, true);
                int errors = CoreErrors(full, 3);
                if ((errors == 0) != (scores[j] == 0))
                    throw new InvalidOperationException("Pencil inverse disagreement");
                best = Math.Min(best, (int)scores[j]);
                original = Math.Min(original, errors);
                if (errors == 0)
                {
                    hits++;
                    proof = TryCoreLift(full, 3, out int level);
                    depth = Math.Max(depth, level);
                    if (proof != null)
                    {
                        lifts++;
                        break;
                    }
                }
                if (KeepsOriginal(full, 3))
                {
                    plan = plan with { OriginalRejected = plan.OriginalRejected + 1 };
                    continue;
                }
                if (prior == null || prior.Loss > scores[j])
                    pool[slot] = prior = new(i, (int)scores[j], terms[(360 * j)..(360 * j + 360)]);
            }
            long[] sizes = old.ByVisible?.ToArray() ?? new long[9];
            sizes[p.Visible] += count;
            bool record = original < old.OriginalErrors || hits > 0;
            arm = arm with
            {
                Starts = arm.Starts + count,
                Records = arm.Records + (record ? 1 : 0),
                LastRecord = record ? arm.Visits + 1 : arm.LastRecord
            };
            plan = plan with
            {
                Deficient = old with
                {
                    Cursor = (i + 1) % list.Work.Length,
                    Passes = old.Passes + (i + 1 == list.Work.Length ? 1 : 0),
                    Errors = best,
                    OriginalErrors = original,
                    Hits = old.Hits + hits,
                    Lifts = old.Lifts + lifts,
                    Depth = depth,
                    GuidedStarts = old.GuidedStarts + (parent != null ? split : 0),
                    Tilted = old.Tilted + (tilt ? 1 : 0),
                    Transferred = old.Transferred + (old.Pool?[slot]?.Profile != i && parent != null ? 1 : 0),
                    Compared = old.Compared + (compare ? 1 : 0),
                    GuidedBetter = old.GuidedBetter + (guided < fresh ? 1 : 0),
                    FreshBetter = old.FreshBetter + (guided > fresh ? 1 : 0),
                    Warm = old.Warm + (old.Pool?[slot]?.Profile == i ? 1 : 0),
                    TwoSliceFits = old.TwoSliceFits + exactSlices,
                    Checked = old.Checked + checkedLanes,
                    ByVisible = sizes,
                    Pool = pool,
                    Schedule = list.Digest
                }
            };
            return proof;
        }

        internal static void ValidateDeficient(CorePlan plan)
        {
            var l = schedule.Value;
            if (plan.Deficient is not { } d)
            {
                if (plan.Arms[11].Visits != 0)
                    throw new InvalidDataException("Missing deficient cursor");
                return;
            }
            if (d.Schedule != l.Digest || (uint)d.Cursor >= l.Work.Length || d.Passes < 0 ||
                d.Passes * l.Work.Length + d.Cursor != plan.Arms[11].Visits ||
                d.Compared < 0 || d.Tilted < 0 || d.Compared + d.Tilted > plan.Arms[11].Visits ||
                d.GuidedBetter + d.FreshBetter > d.Compared || d.GuidedStarts > plan.Arms[11].Starts ||
                d.Pool?.Length != 512 || d.ByVisible?.Length != 9 || d.ByVisible.Sum() != plan.Arms[11].Starts)
                throw new InvalidDataException("Invalid deficient profile checkpoint");
            foreach (var t in d.Pool)
                if (t != null)
                {
                    if ((uint)t.Profile >= l.Work.Length || t.Values.Length != 360)
                        throw new InvalidDataException("Invalid deficient seed");
                    var p = l.Work[t.Profile];
                    CheckLane(t.Values, 0, Locks(p), Tensor(MapTerms(FieldControl(3), p, false)), t.Loss, out _);
                }
        }

        internal static object DeficientSummary(DeficientStats? value)
        {
            var l = schedule.Value;
            var d = value ?? new();
            return new
            {
                representatives = 236,
                raw = 10763,
                l.Covered,
                l.Projected,
                l.Rejected,
                profiles = l.Work.Length,
                profilesByVisible = l.Counts,
                l.Digest,
                d.Cursor,
                d.Passes,
                d.Errors,
                d.OriginalErrors,
                d.Hits,
                d.Lifts,
                d.Depth,
                d.GuidedStarts,
                d.Tilted,
                d.Transferred,
                d.Compared,
                d.GuidedBetter,
                d.FreshBetter,
                d.Warm,
                d.TwoSliceFits,
                d.Checked,
                d.ByVisible,
                nextCase = l.Work[d.Cursor].Case,
                active = d.Pool?.Count(t => t != null) ?? 0
            };
        }

        internal static void TestDeficient()
        {
            var l = schedule.Value;
            var rng = new Random(813);
            var test = l.Work.DistinctBy(p => (p.Axis, p.Left, p.Right, p.Visible)).Concat(l.Work.Take(8)).ToArray();
            foreach (var p in test)
            {
                var locks = Locks(p);
                int[] seed = locks.Select(x => x < 0 ? rng.Next(1, 3) : (int)x).ToArray();
                var target = Tensor(seed);
                var scores = new float[32];
                var terms = RunMasked(target, locks, Array.ConvertAll(seed, x => (float)x), scores, 11, 7);
                if (scores[0] != 0)
                    throw new InvalidOperationException("Lost planted deficient decomposition");
                for (int i = 0; i < scores.Length; i++)
                    CheckLane(terms, i, locks, target, scores[i], out _);
                var shuffled = seed.Chunk(24).Reverse().SelectMany(x => x).ToArray();
                var aligned = Align(MapTerms(shuffled, p, true), p, locks);
                CheckLane(aligned, 0, locks, target, 0, out _);
                var slices = Contract(Array.ConvertAll(target, x => (int)x), 0, Enumerable.Range(0, 8).Select(i => 1 << i).ToArray());
                int[] Units(int n) => Enumerable.Range(0, n).Select(i => 1 << i).ToArray();
                if (!HiddenPossible(slices[2..], Units(p.Left), Units(p.Right), p.Visible))
                    throw new InvalidOperationException("Planted hidden case excluded");
                var costs = new float[128];
                var compact = RunMasked(target, locks, aligned, costs, 17, 4, 112);
                if (costs[0] != 0 || costs.Take(112).Count(x => x <= 512) < 3 || costs.Skip(112).Count(x => x <= 512) < 3)
                    throw new InvalidOperationException("Dropped masked hits");
                for (int i = 0; i < costs.Length; i++)
                    if (costs[i] <= 512)
                        CheckLane(compact, i, locks, target, costs[i], out _);
                if (!MapTerms(MapTerms(seed, p, true), p, false).SequenceEqual(seed))
                    throw new InvalidOperationException("Incorrect pencil chart inverse");
            }
            Console.WriteLine($"Deficient schedule {l.Covered}/236 representatives, {l.Work.Length} profiles, {l.Rejected} excluded. {test.Length} planted CUDA cases passed.");
        }
    }
}
