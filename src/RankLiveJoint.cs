using System.IO.Compression;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    // One leg per distinct product or signed orbit. Holding the other
    // two fixed makes this an exact linear system even for mixed modes.
    // Each column collects all coincident images before reducing modulo p.
    private static (int[] X, int Errors, float Ms) JointStep(int[] x, int p, int[] starts,
        int[] axes, int[][]? images, int seed, int trials, int[][][]? blocks = null, Func<int[], bool>? accept = null)
    {
        int n = 16 * starts.Length;
        int[] offsets = new int[n + 1], sum = new int[4096], touched = new int[4096];
        var nz = new List<int>();
        for (int j = 0; j < n; j++)
        {
            int start = starts[j / 16], axis = axes[j / 16], col = axis * 16 + j % 16, count = 0;
            int[]? image = (blocks?[j / 16] ?? images)?[col];
            int span = image?.Length ?? Width;
            for (int u = 0; u < span; u++)
            {
                int scale = image?[u] ?? (u == col ? 1 : 0);
                if (scale == 0) continue;
                // S3 sends this leg to a different mode in each image.
                int mode = u % Width / 16;
                int t = start + u / Width * Width;
                int b = t + 16 * ((mode + 1) % 3), c = t + 16 * ((mode + 2) % 3);
                for (int v = 0; v < 16; v++) if (x[b + v] != 0)
                    for (int w = 0; w < 16; w++) if (x[c + w] != 0)
                    {
                        int id = Index47(mode, u % 16, 16 * v + w);
                        if (sum[id] == 0) touched[count++] = id;
                        sum[id] += scale * x[b + v] * x[c + w];
                    }
            }
            Array.Sort(touched, 0, count);
            for (int h = 0; h < count; h++)
            {
                int id = touched[h], v = sum[id] % p;
                if (v != 0) nz.Add((id << 8) | (v << 4) | Reciprocal(v, p));
                sum[id] = 0;
            }
            offsets[j + 1] = nz.Count;
        }
        byte[] rhs = Array.ConvertAll(FieldResidual(x, p), v => (byte)v), delta = new byte[n * trials];
        int[] scores = new int[trials];
        float ms;
        if (nz.Count == 0) return (x, rhs.Count(v => v != 0), 0);
        fixed (int* off = offsets, terms = nz.ToArray(), costs = scores)
        fixed (byte* target = rhs, d = delta)
        {
            int rc = FieldModes(p, 4096, n, 1, trials, 2, (uint)seed, off, terms, target, d, costs, out ms);
            if (rc != 0) throw new InvalidOperationException($"CUDA joint field solve failed ({rc})");
        }
        var y = new int[x.Length];
        foreach (int i in Enumerable.Range(0, trials).OrderBy(i => scores[i]))
        {
            x.CopyTo(y, 0);
            for (int j = 0; j < n; j++)
            {
                int v = delta[n * i + j];
                if (v == 0) continue;
                int start = starts[j / 16], col = axes[j / 16] * 16 + j % 16;
                int[]? image = (blocks?[j / 16] ?? images)?[col];
                if (image == null) y[start + col] = (y[start + col] + v) % p;
                else for (int u = 0; u < image.Length; u++)
                    y[start + u] = (y[start + u] + v * image[u]) % p;
            }
            if (scores[i] != 0 && (!HasProducts(y) || accept?.Invoke(y) == false)) continue;
            if (FieldResidual(y, p).Count(v => v != 0) != scores[i])
                throw new InvalidDataException("Joint field replay");
            return (y, scores[i], ms);
        }
        return (x, rhs.Count(v => v != 0), ms);
    }

    private sealed partial class LiveDefect
    {
        public long JointTried { get; set; }
        public long JointEscapes { get; set; }
        public long JointScreened { get; set; }
        public long JointSolves { get; set; }
        public long JointGains { get; set; }
        public double JointMs { get; set; }

        public sealed record PartialTarget(int Id, int P, Entry Leader, long Visits = 0, long Solves = 0);
        public PartialTarget[] Targets { get; set; } = [];
        public long Joint47 { get; set; }

        internal void ImportPartial()
        {
            if (Targets.Length != 0) return;
            using var zip = ZipFile.OpenRead("proofs/Matrix-rank47-screened-run.zip");
            using var file = zip.GetEntry("partial.json")!.Open();
            using var doc = JsonDocument.Parse(file);
            var targets = new List<PartialTarget>();
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                int id = row.GetProperty("index").GetInt32();
                var raw = row.GetProperty("terms").Deserialize<int[][][]>()!
                    .SelectMany(term => term.SelectMany(leg => leg)).ToArray();
                if (raw.Length != 47 * Width) throw new InvalidDataException("Partial target length");
                foreach (int p in new[] { 7, 11, 13 })
                {
                    byte[] f = Array.ConvertAll(raw, v => (byte)Mod(v, p));
                    targets.Add(new(id, p, Inspect(f, 3, [], p)));
                }
            }
            Targets = [.. targets];
        }

        internal void ReturnPartial(int index, int[] x, int errors)
        {
            var t = Targets[index];
            if (errors < t.Leader.Errors)
                Targets[index] = t with { Leader = Inspect(Pack(x), errors, [], t.P) };
        }

        internal (int[]? Hit, double Ms, int P) JointRepair(int rank, int seed, int trials = 2048)
        {
            var rng = new Random(seed);
            int target = -1, p = 7;
            long turn = JointTried++;
            Entry parent;
            if (rank == 47 && Targets.Length > 0 && Joint47++ % 2 == 0)
            {
                long visit = Joint47 / 2;
                target = (int)(visit % Targets.Length);
                var lane = Targets[target];
                parent = lane.Leader;
                p = lane.P;
                turn = lane.Visits + target;
                Targets[target] = lane with { Visits = lane.Visits + 1 };
            }
            else
            {
                var pool = Pool(7, rank);
                var parents = pool.Archive.Concat(pool.Starts).Where(e => e.Errors is > 0 and <= 64).ToArray();
                if (parents.Length == 0) return (null, 0, p);
                parent = parents[rng.Next(parents.Length)];
            }
            int width = 12 + 4 * (int)(turn % 4);
            int[] order = Enumerable.Range(0, rank).ToArray();
            rng.Shuffle(order);
            // Bias half the window toward terms touching the residual.
            int cell = parent.Support[rng.Next(parent.Errors)] >> 8;
            int Touch(int t) => Enumerable.Range(0, 3).Count(a =>
                parent.Factors[Width * t + 16 * a + ((cell >> (8 - 4 * a)) & 15)] != 0);
            var ids = order.OrderByDescending(Touch).Take(width / 2).Concat(order).Distinct().Take(width).ToArray();
            ulong mask = ids.Aggregate(0UL, (m, t) => m | (1UL << t));
            // One quarter are deliberately intermediate moves. A bound on
            // an exact replacement says nothing about an uphill trajectory.
            if ((turn / 4 + turn % 4) % 4 == 0) JointEscapes++;
            else if (Screen(parent, p, mask, out _)) { JointScreened++; return (null, 0, p); }
            int[] starts = ids.Select(t => t * Width).ToArray(), x = Array.ConvertAll(parent.Factors, v => (int)v);
            var axes = ids.Select(_ => rng.Next(3)).ToArray();
            // Open the two held legs at a missing cell. These edits can
            // increase the score, so keep the unmodified parent as the bar.
            if ((turn & 1) == 1)
                for (int i = 0; i < 2; i++)
                    for (int a = 0; a < 3; a++) if (a != axes[i])
                    {
                        int pos = starts[i] + 16 * a + ((cell >> (8 - 4 * a)) & 15);
                        if (x[pos] == 0) x[pos] = rng.Next(1, p);
                    }
            double ms = 0;
            int best = parent.Errors;
            int[]? winner = null;
            // Permit an uphill first move and refit all three legs in turn.
            for (int pass = 0; pass < 3; pass++)
            {
                var result = JointStep(x, p, starts, axes, null, rng.Next(), trials);
                JointSolves++;
                JointMs += result.Ms;
                ms += result.Ms;
                x = result.X;
                if (result.Errors == 0) return (x.Chunk(Width).Where(t => HasProducts(t)).SelectMany(t => t).ToArray(), ms, p);
                if (result.Errors < best) { best = result.Errors; winner = x; }
                for (int i = 0; i < axes.Length; i++) axes[i] = (axes[i] + 1) % 3;
            }
            if (target >= 0)
            {
                var lane = Targets[target];
                Targets[target] = lane with
                {
                    Solves = lane.Solves + 3,
                    Leader = winner == null ? parent : Inspect(Pack(winner), best, [], p)
                };
            }
            if (winner != null)
            {
                JointGains++;
                if (p == 7)
                {
                    int island = Array.IndexOf(Pool(p, rank).Starts, parent);
                    if (island >= 0) ReturnStart(island, winner, best);
                    Seed(winner, p);
                }
            }
            return (null, ms, p);
        }
    }
}
