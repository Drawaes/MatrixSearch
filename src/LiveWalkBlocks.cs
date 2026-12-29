using System.Diagnostics;
using System.Numerics;
using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        public sealed record BlockMix(int Anchor, int[] Splits, SupportStep Reduction, SupportStep[] Flips);
        public sealed record BlockStart(int Rows, int Seed, BlockMix? Mix = null, bool Control = false);
        public sealed record BlockPair(int Seed, int Count, int Depth, BlockStart[] Starts);
        public Dictionary<int, BlockPair> PendingBlocks { get; set; } = [];
        public sealed class BlockStats
        {
            public long Batches { get; set; }
            public long Seeds { get; set; }
            public long Splits { get; set; }
            public long Reductions { get; set; }
            public long Flips { get; set; }
            public long MixedA { get; set; }
            public long MixedC { get; set; }
            public long RejectedMixes { get; set; }
            public double CpuMs { get; set; }
        }
        public Dictionary<string, BlockStats> BlockVariants { get; set; } = [];
        public long BlockStarts { get; set; }
        public long BlockSeeds { get; set; }
        public long BlockFallbacks { get; set; }
        public long BlockDuplicates { get; set; }
        public long BlockDependent { get; set; }
        public long BlockCaptures { get; set; }
        public long BlockAccepted { get; set; }
        public List<Parent> Block48 { get; set; } = [];
        public long Block48Starts { get; set; }

        // Alternate with the pool on route 3. Keep fresh squares and rank-48
        // turns on their own cursors, including after checkpoint recovery.
        internal static int BlockRows(long visit) => (visit % 12) switch { 2 => 2, 8 => 3, _ => 0 };
        internal static string BlockName(int rows) => rows == 2 ? "BinaryBlock22" : "BinaryBlock31";
        internal static string BlockName(BlockStart start) => BlockName(start.Rows) +
            (start.Control ? "Control" : start.Mix == null ? "" : "Mixed");

        internal sealed record BlockRoot(int[] Top, int[] Bottom);
        private static readonly Lazy<BlockRoot?> Halves = new(() => LoadBlock(2, "2x4x4_m26_ZT"));
        private static readonly Lazy<BlockRoot?> Slabs = new(() => LoadBlock(3, "3x4x4_m38_Z"));

        private static BlockRoot? LoadBlock(int rows, string name)
        {
            try
            {
                var path = $"upstream/schemes/schemes/known/alpha_tensor/{name}.json";
                using var file = JsonDocument.Parse(File.ReadAllBytes(path));
                int rank = rows == 2 ? 26 : 38;
                int[][]? Read(string key, int size)
                {
                    if (!file.RootElement.TryGetProperty(key, out var data))
                        return null;
                    var a = data.Deserialize<int[][]>();
                    return a?.Length == rank && a.All(t => t?.Length == size) ? a : null;
                }
                if (file.RootElement.ValueKind != JsonValueKind.Object ||
                    Read("u", rows * 4) is not { } u || Read("v", 16) is not { } v ||
                    Read("w", rows * 4) is not { } w)
                    return null;

                // W is stored in trace order, with a row stride of 'rows'.
                int[] Embed(int offset)
                {
                    int[] f = new int[rank * Width];
                    for (int t = 0; t < rank; t++)
                    {
                        u[t].CopyTo(f, t * Width + 4 * offset);
                        v[t].CopyTo(f, t * Width + 16);
                        for (int k = 0; k < 4; k++)
                            w[t].AsSpan(k * rows, rows).CopyTo(f.AsSpan(t * Width + 32 + 4 * k + offset));
                    }
                    return f;
                }
                var top = Embed(0);
                var bottom = rows == 2 ? Embed(2) : new int[16 * Width];
                if (rows == 3)
                    for (int j = 0; j < 4; j++)
                        for (int k = 0; k < 4; k++)
                        {
                            int t = 4 * j + k;
                            bottom[t * Width + 12 + j] = bottom[t * Width + 16 + t] = bottom[t * Width + 35 + 4 * k] = 1;
                        }
                Verify([.. top, .. bottom], 0, 1);
                return new(Array.ConvertAll(top, x => x & 1), Array.ConvertAll(bottom, x => x & 1));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or InvalidDataException)
            {
                return null;
            }
        }

        internal static BlockRoot? RootFor(int rows) => rows switch { 2 => Halves.Value, 3 => Slabs.Value, _ => null };

        // Only change the contraction and column bases of the bottom rows.
        // A shared B then allows a flip that mixes the two row spaces.
        internal static int[]? ComposeBlock(BlockRoot root, int seed)
        {
            var rng = new Random(seed);
            var bottom = root.Bottom;
            for (int k = 0; k < 8; k++)
            {
                int dst = rng.Next(4);
                bottom = Sandwich(bottom, 2, 4, 1 + k % 2, dst, (dst + rng.Next(1, 4)) % 4);
            }
            int x = -1, y = -1, matches = 0;
            for (int i = 0; i < root.Top.Length; i += Width)
                for (int j = 0; j < bottom.Length; j += Width)
                    if (root.Top.AsSpan(i + 16, 16).SequenceEqual(bottom.AsSpan(j + 16, 16)) && rng.Next(++matches) == 0)
                        (x, y) = (i, root.Top.Length + j);
            if (matches == 0)
                return null;
            int[] f = [.. root.Top, .. bottom];
            if (rng.Next(2) == 0)
                (x, y) = (y, x);
            RankBinary.Flip(f, 16, [1, x, y]);
            Verify(f, 2, 1);
            return f;
        }

        private static (int A, int C) BlockAnchors(ulong[] terms, int rows)
        {
            ulong a = (1UL << (4 * rows)) - 1, c = ((1UL << rows) - 1) * 0x1111UL << 32;
            int i = Array.FindIndex(terms, t => (t & a) != 0 && (t & (Leg(0) ^ a)) != 0);
            int j = Array.FindIndex(terms, t => (t & c) != 0 && (t & (Leg(2) ^ c)) != 0);
            if (i < 0 || j < 0 || i == j)
                throw new InvalidDataException("Missing cross-block flip");
            return (i, j);
        }

        internal static (int A, int C) BlockSpread(ReadOnlySpan<ulong> terms, int rows)
        {
            ulong a = (1UL << (4 * rows)) - 1, c = ((1UL << rows) - 1) * 0x1111UL << 32;
            int left = 0, right = 0;
            foreach (ulong t in terms)
            {
                if ((t & a) != 0 && (t & (Leg(0) ^ a)) != 0)
                    left++;
                if ((t & c) != 0 && (t & (Leg(2) ^ c)) != 0)
                    right++;
            }
            return (left, right);
        }

        // A B C = A (B+D) C + A D C. Collect products on the shared
        // middle leg D until their A or C factors have a binary dependency.
        internal static ulong[] RaiseBlock(ulong[] terms, int anchor, int[] splits)
        {
            if ((uint)anchor >= terms.Length)
                throw new InvalidDataException("Invalid block anchor");
            ulong d = terms[anchor] & Leg(1);
            ulong[] raised = new ulong[terms.Length + splits.Length];
            terms.CopyTo(raised, 0);
            for (int k = 0; k < splits.Length; k++)
            {
                int i = splits[k];
                if ((uint)i >= terms.Length || (terms[i] & Leg(1)) == d || raised[i] != terms[i])
                    throw new InvalidDataException("Invalid block split");
                raised[i] ^= d;
                raised[terms.Length + k] = (terms[i] & ~Leg(1)) | d;
            }
            return raised;
        }

        internal static int[] ReplayBlock(BlockStart start)
        {
            if (RootFor(start.Rows) is not { } root || ComposeBlock(root, start.Seed) is not { } f)
                throw new InvalidDataException("Missing block root");
            if (start.Mix is not { } mix)
                return f;
            var rootTerms = RankBinary.Pack(f);
            int n = rootTerms.Length;
            var (i, j) = BlockAnchors(rootTerms, start.Rows);
            if (start.Control || mix.Anchor != i || mix.Splits == null || mix.Splits.Length != 4 - start.Rows ||
                mix.Reduction is not { Collapse: true, Axis: 0 or 2 } reduction ||
                reduction.Pivot != (reduction.Axis == 0 ? i : j) ||
                reduction.Mask != ((1UL << i) | (1UL << j) | (((1UL << mix.Splits.Length) - 1) << n)) ||
                mix.Flips is not { Length: >= 2 and <= 6 })
                throw new InvalidDataException("Invalid block path");
            var terms = RaiseBlock(rootTerms, mix.Anchor, mix.Splits);
            terms = ApplySupport(terms, reduction);
            foreach (var flip in mix.Flips)
            {
                if (flip is not { Collapse: false } || BitOperations.PopCount(flip.Mask) != 2)
                    throw new InvalidDataException("Invalid block flip");
                terms = ApplySupport(terms, flip);
            }
            var (a, c) = BlockSpread(terms, start.Rows);
            if (terms.Length != n + mix.Splits.Length - 1 || a < 2 || c < 2)
                throw new InvalidDataException("Invalid block descent");
            var result = RankBinary.Expand(terms);
            Verify(result, 2, 1);
            return result;
        }

        internal static (ulong X, ulong Y, int Score) ScoreBlockFlip(ulong x, ulong y, int shared,
            int rows, (int A, int C) spread)
        {
            // With one shared leg the support sum factors directly. Only this pair changes.
            ulong u = x ^ (y & Leg((shared + 2) % 3));
            ulong v = y ^ (x & Leg((shared + 1) % 3));
            var before = BlockSpread([x, y], rows);
            var after = BlockSpread([u, v], rows);
            int left = spread.A - before.A + after.A, right = spread.C - before.C + after.C;
            int score = 10 * (left + right) + 3 * Math.Min(left, right) + (before == (0, 0) ? 0 : 1);
            return (u, v, score);
        }

        // The first flip leaves one mixed A and one mixed C sharing B.
        // Their XOR on either outer leg recovers a factor of the original
        // block. Match it with a single repeated factor (3+1) or a pair
        // summing to that factor (2+2). Pivot across the row boundary.
        private static BlockMix? MixBlock(ulong[] terms, int rows, Random rng)
        {
            int n = terms.Length;
            var (i, j) = BlockAnchors(terms, rows);
            List<(int Axis, int[] Splits)> choices = [];
            for (int axis = 0; axis <= 2; axis += 2)
            {
                ulong mask = Leg(2 - axis);
                ulong target = (terms[i] ^ terms[j]) & mask;
                for (int k = 0; k < n; k++)
                {
                    if (((terms[k] ^ terms[i]) & Leg(1)) == 0)
                        continue;
                    if (rows == 3)
                    {
                        if ((terms[k] & mask) == target)
                            choices.Add((axis, [k]));
                        continue;
                    }
                    for (int l = 0; l < k; l++)
                        if (((terms[l] ^ terms[i]) & Leg(1)) != 0 && ((terms[l] ^ terms[k]) & mask) == target)
                            choices.Add((axis, [l, k]));
                }
            }
            if (choices.Count == 0)
                return null;
            var (free, splits) = choices[rng.Next(choices.Count)];
            var raised = RaiseBlock(terms, i, splits);
            ulong circuit = (1UL << i) | (1UL << j) | (((1UL << splits.Length) - 1) << n);
            var reduction = new SupportStep(free, circuit, free == 0 ? i : j, true);
            ulong[] current = ApplySupport(raised, reduction);
            if (current.Length != raised.Length - 1)
                return null;
            List<SupportStep> path = [];
            HashSet<ulong> removed = [];
            for (int step = 0; step < 6; step++)
            {
                int best = -1, ties = 0;
                int pivot = -1, other = -1, axis = -1;
                var baseline = BlockSpread(current, rows);
                for (int x = 0; x < current.Length; x++)
                    for (int y = 0; y < current.Length; y++)
                    {
                        if (x == y)
                            continue;
                        for (int shared = 0; shared < 3; shared++)
                        {
                            if (((current[x] ^ current[y]) & Leg(shared)) != 0 || PairMerge(current[x], current[y]))
                                continue;
                            var (u, v, score) = ScoreBlockFlip(current[x], current[y], shared, rows, baseline);
                            if (score < best || removed.Contains(u) || removed.Contains(v))
                                continue;
                            if (score > best)
                            {
                                best = score;
                                ties = 0;
                            }
                            if (rng.Next(++ties) == 0)
                                (pivot, other, axis) = (x, y, (shared + 1) % 3);
                        }
                    }
                if (pivot < 0)
                    break;
                var move = new SupportStep(axis, (1UL << pivot) | (1UL << other), pivot);
                removed.Add(current[pivot]);
                removed.Add(current[other]);
                current = ApplySupport(current, move);
                path.Add(move);
            }
            var spread = BlockSpread(current, rows);
            return path.Count >= 2 && spread.A >= 2 && spread.C >= 2
                ? new(i, splits, reduction, [.. path]) : null;
        }

        internal bool PrepareBlocks(int rows, int count, ref int seed, ref int depth, out int[][] seeds, out BlockStart[]? starts)
        {
            long begin = Stopwatch.GetTimestamp();
            List<int[]> inputs = [];
            List<BlockStart> paths = [];
            if (PendingBlocks.Remove(rows, out var pair) && pair.Count == count && RootFor(rows) != null)
            {
                if (pair.Depth is < 0 or > 1 || pair.Starts is not { Length: >= 1 and <= 8 } || pair.Starts.Length > count ||
                    pair.Starts.Any(s => s == null || s.Rows != rows || s.Control != pair.Starts[0].Control ||
                        s.Control != (s.Mix == null)))
                    throw new InvalidDataException("Invalid matched block controls");
                seed = pair.Seed;
                depth = pair.Depth;
                paths.AddRange(pair.Starts);
                inputs.AddRange(paths.Select(ReplayBlock));
            }
            else if (RootFor(rows) is { } root)
            {
                // Alternate which arm sees the novelty archive first. Keep
                // lane roots, RNG, ceiling and walk length matched on resume.
                string mixedName = BlockName(rows) + "Mixed";
                if (!BlockVariants.TryGetValue(mixedName, out var construction))
                    BlockVariants[mixedName] = construction = new();
                long pass = construction.Batches;
                bool controlFirst = pass % 2 != 0;
                if (rows == 2)
                    depth = (int)((pass + pass / 2) % 2);
                List<BlockStart> pending = [];
                var rng = new Random(seed);
                var check = new DependencySearch(2);
                HashSet<string> profiles = [], signatures = [];
                for (int trial = 0; trial < 96 && inputs.Count < Math.Min(8, count); trial++)
                {
                    int key = rng.Next();
                    if (ComposeBlock(root, key) is not { } f)
                        continue;
                    if (check.Analyze(f, false).Relations.Count != 0)
                    {
                        BlockDependent++;
                        continue;
                    }
                    var terms = RankBinary.Pack(f);
                    var mix = MixBlock(terms, rows, new Random(key));
                    if (mix == null)
                    {
                        construction.RejectedMixes++;
                        continue;
                    }
                    var path = new BlockStart(rows, key, mix);
                    var mixed = ReplayBlock(path);
                    if (check.Analyze(mixed, false).Relations.Count != 0)
                    {
                        BlockDependent++;
                        continue;
                    }
                    // Require distinct invariants within both arms and across the pair.
                    string s = new LiveEquivalence(f).Signature, t = new LiveEquivalence(mixed).Signature;
                    string u = LiveSpan.Profile(terms), v = LiveSpan.Profile(RankBinary.Pack(mixed));
                    if (s == t || u == v || signatures.Contains(s) || signatures.Contains(t) ||
                        profiles.Contains(u) || profiles.Contains(v))
                    {
                        BlockDuplicates++;
                        continue;
                    }
                    signatures.Add(s);
                    signatures.Add(t);
                    profiles.Add(u);
                    profiles.Add(v);
                    var control = new BlockStart(rows, key, Control: true);
                    inputs.Add(controlFirst ? f : mixed);
                    paths.Add(controlFirst ? control : path);
                    pending.Add(controlFirst ? path : control);
                }
                if (paths.Count > 0)
                    PendingBlocks[rows] = new(seed, count, depth, [.. pending]);
            }
            seeds = inputs.ToArray();
            starts = inputs.Count == 0 ? null : paths.ToArray();
            if (starts == null)
            {
                BlockFallbacks++;
                return false;
            }
            string name = BlockName(starts[0]);
            if (!BlockVariants.TryGetValue(name, out var stats))
                BlockVariants[name] = stats = new();
            stats.Batches++;
            for (int k = 0; k < seeds.Length; k++)
            {
                var (a, c) = BlockSpread(RankBinary.Pack(seeds[k]), rows);
                stats.Seeds++;
                stats.MixedA += a;
                stats.MixedC += c;
                if (starts[k].Mix is not { } mix)
                    continue;
                stats.Splits += mix.Splits.Length;
                stats.Reductions++;
                stats.Flips += mix.Flips.Length;
            }
            stats.CpuMs += Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
            BlockSeeds += seeds.Length;
            BlockStarts++;
            return true;
        }
    }
}
