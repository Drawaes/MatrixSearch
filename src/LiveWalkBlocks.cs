using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        public sealed record BlockStart(int Rows, int Seed);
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
        private static int BlockRows(long visit) => (visit % 12) switch { 2 => 2, 8 => 3, _ => 0 };
        private static string BlockName(int rows) => rows == 2 ? "BinaryBlock22" : "BinaryBlock31";

        private sealed record BlockRoot(int[] Top, int[] Bottom);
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
                    if (!file.RootElement.TryGetProperty(key, out var data)) return null;
                    var a = data.Deserialize<int[][]>();
                    return a?.Length == rank && a.All(t => t?.Length == size) ? a : null;
                }
                if (file.RootElement.ValueKind != JsonValueKind.Object ||
                    Read("u", rows * 4) is not { } u || Read("v", 16) is not { } v ||
                    Read("w", rows * 4) is not { } w) return null;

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

        private static BlockRoot? RootFor(int rows) => rows switch { 2 => Halves.Value, 3 => Slabs.Value, _ => null };

        // Only change the contraction and column bases of the bottom rows.
        // A shared B then allows a flip that mixes the two row spaces.
        private static int[]? ComposeBlock(BlockRoot root, int seed)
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
            if (matches == 0) return null;
            int[] f = [.. root.Top, .. bottom];
            if (rng.Next(2) == 0) (x, y) = (y, x);
            RankBinary.Flip(f, 16, [1, x, y]);
            Verify(f, 2, 1);
            return f;
        }

        private bool PrepareBlocks(int rows, int count, int seed, out int[][] seeds, out BlockStart[]? starts)
        {
            List<int[]> inputs = [];
            List<BlockStart> paths = [];
            if (RootFor(rows) is { } root)
            {
                var rng = new Random(seed);
                var check = new DependencySearch(2);
                HashSet<string> profiles = [], signatures = [];
                for (int trial = 0; trial < 96 && inputs.Count < Math.Min(8, count); trial++)
                {
                    int key = rng.Next();
                    if (ComposeBlock(root, key) is not { } f) continue;
                    if (check.Analyze(f, false).Relations.Count != 0) { BlockDependent++; continue; }
                    // Different invariant values certify inequivalence. Treat
                    // collisions conservatively and skip the candidate.
                    if (!signatures.Add(new LiveEquivalence(f).Signature) ||
                        !profiles.Add(LiveSpan.Profile(RankBinary.Pack(f)))) { BlockDuplicates++; continue; }
                    inputs.Add(f);
                    paths.Add(new(rows, key));
                }
            }
            seeds = inputs.ToArray();
            starts = inputs.Count == 0 ? null : paths.ToArray();
            if (starts == null) { BlockFallbacks++; return false; }
            BlockSeeds += seeds.Length;
            BlockStarts++;
            return true;
        }
    }
}
