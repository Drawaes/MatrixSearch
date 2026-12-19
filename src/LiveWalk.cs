using System.Buffers;
using System.Runtime.InteropServices;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        // A route keeps its own rank, field and grid across restarts.
        private static readonly (int P, int Rank)[] Routes =
            [(2,47), (3,48), (0,48), (2,49), (5,48), (3,49), (7,48), (0,49), (5,49), (7,49)];
        private static readonly int[] Schedule = [0, 1, 2, 3, 4, 5, 0, 6, 7, 0, 8, 9];

        public sealed record Parent(byte[] Data, int Changed, int? Failures);
        public sealed record Hit(int P, int Denominator, int[] Factors);
        public LiveWalk() { }
        public long Batches { get; set; }
        public long[] Visits { get; set; } = new long[Routes.Length];
        public List<Parent>[] Pools { get; set; } = Routes.Select(_ => new List<Parent>()).ToArray();
        public Queue<ulong> Recent { get; set; } = [];
        public HashSet<string> Hits { get; set; } = [];
        public Queue<Hit> Pending { get; set; } = [];
        public long Walks { get; set; }
        public long Flips { get; set; }
        public long Splits { get; set; }
        public long Merges { get; set; }
        public long Rejected { get; set; }
        public long Sandwiches { get; set; }
        public long Exchanges { get; set; }
        public long Aligned { get; set; }
        public long Meta { get; set; }
        public long Sampled { get; set; }
        public long Scored { get; set; }
        public long Known { get; set; }
        public long Repeats { get; set; }
        public int Minimum { get; set; } = 65;
        public double KernelMs { get; set; }

        public object Summary() => new
        {
            Batches, Walks, Flips, Splits, Merges, Rejected, KernelMs, Sandwiches, Exchanges, Aligned,
            Meta, Sampled, Scored, Minimum, Known, Repeats, Novel = Hits.Count, Pending = Pending.Count,
            Routes = Routes.Select((route, i) => new
            {
                route.P, route.Rank, Visits = Visits[i],
                Parents = Pools[i].Select(x => new { Rank = x.Data.Length / Width, x.Changed, x.Failures })
            })
        };

        private static sbyte[] Pack(int[] f) => Array.ConvertAll(f, x => checked((sbyte)x));
        private static int[] Expand(ReadOnlySpan<sbyte> bytes)
        {
            int[] f = new int[bytes.Length];
            for (int i = 0; i < bytes.Length; i++) f[i] = bytes[i];
            return f;
        }

        private static void Verify(int[] f, int p, int den)
        {
            if (f.Length % Width != 0 || f.Length / Width is < 2 or > 64 ||
                f.AsSpan().ContainsAnyExceptInRange(p == 0 ? -127 : 0, p == 0 ? 127 : p - 1) || !HasProducts(f))
                throw new InvalidDataException("Invalid walk factors");
            // 64 * 127^3 + 16^3 fits in Int32. Reduce once per tensor entry.
            foreach (int r in GridResidual(f, den))
                if (p == 0 ? r != 0 : r % p != 0) throw new InvalidDataException("Walk tensor mismatch");
        }

        // Exact multiset keys, including multiplicities. Pack the binary
        // returns since almost every short excursion revisits a known seed.
        private static string Key(ReadOnlySpan<sbyte> data, int p)
        {
            int n = data.Length / Width;
            if (p == 2)
            {
                if (data.ContainsAnyExceptInRange((sbyte)0, (sbyte)1)) throw new InvalidDataException("Binary residue");
                Span<ulong> terms = stackalloc ulong[n];
                for (int t = 0; t < n; t++)
                {
                    ulong word = 0;
                    for (int h = 0; h < Width; h++) word |= (ulong)(byte)data[t * Width + h] << h;
                    terms[t] = word;
                }
                terms.Sort();
                return Convert.ToBase64String(MemoryMarshal.AsBytes(terms));
            }
            var keys = new string[n];
            for (int i = 0; i < n; i++)
                keys[i] = Convert.ToBase64String(MemoryMarshal.AsBytes(data.Slice(i * Width, Width)));
            Array.Sort(keys, StringComparer.Ordinal);
            return string.Concat(keys);
        }

        private void Inspect(ReadOnlySpan<sbyte> data, int p, int den)
        {
            string key = Key(data, p);
            if (p == 2 && Obstructed.Value.Contains(key)) { Known++; return; }
            key = $"{p}/{den}/{key}";
            if (Hits.Contains(key)) { Repeats++; return; }
            int[] f = Expand(data);
            Verify(f, p, den);
            Hits.Add(key);
            Pending.Enqueue(new Hit(p, den, f));
        }

        private static int Changed(int[] input, int[] output)
        {
            ulong matched = 0;
            int changed = 0;
            for (int i = 0; i < input.Length; i += Width)
            {
                int j = 0;
                for (; j < output.Length; j += Width)
                {
                    ulong bit = 1UL << (j / Width);
                    if ((matched & bit) != 0 || !input.AsSpan(i, Width).SequenceEqual(output.AsSpan(j, Width))) continue;
                    matched |= bit;
                    break;
                }
                if (j == output.Length) changed++;
            }
            return changed;
        }

        // A bounded, checkpointable churn filter for restarts only. Low-rank
        // hits always use the full key, independent of this history.
        private bool Remember(string key, int p, int den)
        {
            ulong hash = (ulong)(p * 32 + den);
            foreach (char c in key) hash = unchecked((hash ^ c) * 1099511628211UL);
            if (Recent.Contains(hash)) return false;
            if (Recent.Count >= 512) Recent.Dequeue();
            Recent.Enqueue(hash);
            return true;
        }

        private void Feedback(int route, int[][] seeds, int den, int count, sbyte[] output, int[] stats, Random random)
        {
            int p = Routes[route].P;
            var pool = Pools[route];
            var seen = seeds.Select(f => Key(Pack(f), p)).ToHashSet();
            foreach (var parent in pool) seen.Add(Key(MemoryMarshal.Cast<byte, sbyte>(parent.Data), p));
            var fresh = new List<Parent>();
            // Sample low ranks and a spread across the batch, even when
            // short binary returns dominate the low end of the histogram.
            var eligible = Enumerable.Range(0, count).Where(i => stats[5 * i] > 47).ToArray();
            random.Shuffle(eligible);
            foreach (int i in eligible.OrderBy(i => stats[5 * i]).Take(12).Concat(eligible.Take(12)).Distinct())
            {
                var data = output.AsSpan(i * 64 * Width, stats[i * 5] * Width);
                string key = Key(data, p);
                if (!seen.Add(key) || !Remember(key, p, den)) continue;
                int[] f = Expand(data);
                Verify(f, p, den);
                fresh.Add(new Parent(MemoryMarshal.AsBytes(data).ToArray(), Changed(seeds[i % seeds.Length], f), null));
                Sampled++;
            }
            if (fresh.Count == 0) return;
            // The mod-4 score depends on the row order and temporary rank.
            // Keep a low-rank and a diverse restart independently of it.
            var low = fresh.OrderBy(x => x.Data.Length).ThenByDescending(x => x.Changed).First();
            var far = fresh.MaxBy(x => x.Changed)!;
            var next = new List<Parent> { low, far };
            if (p == 2)
            {
                var scored = new List<Parent>();
                foreach (var parent in next.Distinct())
                {
                    int[] f = Expand(MemoryMarshal.Cast<byte, sbyte>(parent.Data));
                    int failures = RankBinary.Obstructions(f, 4, out _, out _);
                    scored.Add(parent with { Failures = failures });
                    Scored++;
                }
                var best = scored.Concat(pool.Where(x => x.Failures.HasValue))
                    .OrderBy(x => x.Failures).ThenBy(x => x.Data.Length).First();
                next = [best, .. scored];
            }
            Pools[route] = next.Distinct().ToList();
        }

        public int[]? Step(int seed, int count, out int p)
        {
            if (count is < 1 or > 65536) throw new ArgumentOutOfRangeException(nameof(count));
            if (Pending.Count == 0) Batch(seed, count);
            p = 0;
            if (!Pending.TryDequeue(out var hit)) return null;
            p = hit.P;
            if (hit.Factors.Length > 47 * Width || hit.Denominator is not (1 or 16) ||
                p is not (0 or 2 or 3 or 5 or 7) || (p != 0 && hit.Denominator != 1))
                throw new InvalidDataException("Invalid queued walk hit");
            Verify(hit.Factors, p, hit.Denominator);
            return p == 0 ? Array.ConvertAll(hit.Factors, x => x * (Scale / hit.Denominator)) : hit.Factors;
        }

        private void Batch(int seed, int count)
        {
            int route = Schedule[Batches % Schedule.Length];
            var (p, rank) = Routes[route];
            int den = p == 0 && rank == 48 ? 16 : 1;
            var random = new Random(seed);
            long visit = Visits[route];
            var pool = Pools[route];
            int[][] seeds;
            if (visit % 3 != 0 && pool.Count > 0)
            {
                int size = pool[(int)((visit - visit / 3 - 1) % pool.Count)].Data.Length;
                seeds = pool.Where(x => x.Data.Length == size)
                    .Select(x => Expand(MemoryMarshal.Cast<byte, sbyte>(x.Data))).ToArray();
                if (visit % 3 == 2 && p != 0 && size < 54 * Width)
                    for (int i = 0; i < seeds.Length; i++)
                        seeds[i] = Exchange(seeds[i], p, random);
                Meta++;
            }
            else seeds = Fresh(p, rank, count, visit / 3, random);
            int n = seeds[0].Length / Width;
            int limit = Math.Max(n, random.Next(3) == 0 ? n + 1 : 54);
            limit = Math.Min(limit, 64);
            int steps = limit <= 50 ? 96 : 192;
            var input = new sbyte[seeds.Length * n * Width];
            for (int i = 0; i < seeds.Length; i++)
            {
                Verify(seeds[i], p, den);
                Pack(seeds[i]).CopyTo(input, i * n * Width);
            }
            var output = ArrayPool<sbyte>.Shared.Rent(count * 64 * Width);
            var stats = new int[count * 5];
            try
            {
                fixed (sbyte* x = input, y = output)
                fixed (int* z = stats)
                {
                    int rc = Discover(p, n, limit, steps, 0, count, seeds.Length, (uint)random.Next(), x, y, z, out float ms);
                    if (rc != 0) throw new InvalidOperationException($"GPU walk error {rc}");
                    KernelMs += ms;
                }
                for (int i = 0; i < count; i++)
                {
                    int j = 5 * i, k = stats[j];
                    if (k < 2 || k > limit || k != n + stats[j + 2] - stats[j + 3])
                        throw new InvalidDataException("Walk rank accounting");
                    Flips += stats[j + 1];
                    Splits += stats[j + 2];
                    Merges += stats[j + 3];
                    Rejected += stats[j + 4];
                    Minimum = Math.Min(Minimum, k);
                    if (k <= 47) Inspect(output.AsSpan(i * 64 * Width, k * Width), p, den);
                }
                Feedback(route, seeds, den, count, output, stats, random);
                Walks += count;
                Visits[route]++;
                Batches++;
            }
            finally { ArrayPool<sbyte>.Shared.Return(output); }
        }
    }
}
