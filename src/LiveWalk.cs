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
        public LiveQuotient Graph { get; set; } = new();
        public void InitializeGraph() => Graph.Initialize(Binary.Value);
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
        public long Segments { get; set; }
        public long Reinforced { get; set; }
        public long Known { get; set; }
        public long Repeats { get; set; }
        public int Minimum { get; set; } = 65;
        public double KernelMs { get; set; }

        public object Summary() => new
        {
            Batches, Walks, Flips, Splits, Merges, Rejected, KernelMs, Sandwiches, Exchanges, Aligned,
            Meta, Sampled, Scored, Segments, Reinforced, Minimum, Known, Repeats, Novel = Hits.Count, Pending = Pending.Count,
            quotient = Graph.Summary(),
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

        private void Inspect(ReadOnlySpan<sbyte> data, int p, int den, int source, bool sampledKnown = false)
        {
            string key = Key(data, p);
            bool reference = p == 2 && Obstructed.Value.Contains(key);
            key = $"{p}/{den}/{key}";
            bool repeat = Hits.Contains(key);
            // The GPU already counted a sampled return. Its exact factors
            // still identify a real graph edge, even for an old raw key.
            if (!sampledKnown)
            {
                if (reference) { Known++; return; }
                if (repeat) { Repeats++; return; }
            }
            int[] f = Expand(data);
            Verify(f, p, den);
            bool lift = p != 2 || Graph.Observe(source, f, true);
            if (reference || repeat) return;
            Hits.Add(key);
            if (lift || f.Length < 47 * Width) Pending.Enqueue(new Hit(p, den, f));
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

        [LibraryImport("matrix_discovery", EntryPoint = "discover_walk")]
        private static partial int DiscoverWalk(int p, int rank, int limit, int steps, int mode, int count,
            int seeds, uint random, sbyte* input, sbyte* output, Stats* stats, out float ms, int* index, ulong* known);

        [LibraryImport("matrix_discovery", EntryPoint = "discover_walk_binary")]
        private static partial int DiscoverBinary(int rank, int limit, int steps, int mode, int count,
            int seeds, uint random, sbyte* input, sbyte* output, Stats* stats, out float ms, int* index, ulong* known, int rows);

        [StructLayout(LayoutKind.Sequential)]
        private struct Stats
        {
            public int Rank, Flips, Splits, Merges, Rejected, Minimum, Known, Hit, Start;
        }

        // Sample the lowest ranks in 16 buckets plus 16 evenly spaced walks.
        // Score binary candidates before selecting the next segment's parents.
        private Parent? Feedback(int route, int[][] seeds, int den, sbyte[] output, Stats[] stats, int[] index,
            List<Parent> continuations)
        {
            int p = Routes[route].P;
            var pool = Pools[route];
            var seen = seeds.Select(f => Key(Pack(f), p)).ToHashSet();
            foreach (var parent in pool) seen.Add(Key(MemoryMarshal.Cast<byte, sbyte>(parent.Data), p));
            var fresh = new List<Parent>();
            for (int slot = 0; slot < 32; slot++)
            {
                int id = index[slot + 1];
                if (id < 0) continue;
                var data = output.AsSpan(slot * 64 * Width, stats[id].Rank * Width);
                string key = Key(data, p);
                if (!seen.Add(key) || !Remember(key, p, den)) continue;
                int[] f = Expand(data);
                Verify(f, p, den);
                fresh.Add(new Parent(MemoryMarshal.AsBytes(data).ToArray(), Changed(seeds[id % seeds.Length], f), null));
                Sampled++;
            }
            if (fresh.Count == 0) return null;
            var low = fresh.OrderBy(x => x.Data.Length).ThenByDescending(x => x.Changed).First();
            var far = fresh.MaxBy(x => x.Changed)!;
            if (p != 2)
            {
                Pools[route] = [.. new[] { low, far }.Distinct()];
                return low;
            }

            // Compare a mix of low-rank and diverse samples. Only a zero
            // obstruction count is independent of the elimination order.
            var candidates = fresh.OrderBy(x => x.Data.Length).Take(4)
                .Concat(fresh.OrderByDescending(x => x.Changed)).Distinct().Take(8).ToArray();
            Parallel.For(0, candidates.Length, new ParallelOptions { MaxDegreeOfParallelism = 4 }, i =>
            {
                var parent = candidates[i];
                int[] f = Expand(MemoryMarshal.Cast<byte, sbyte>(parent.Data));
                int failures = RankBinary.Obstructions(f, 4, out _, out _);
                candidates[i] = parent with { Failures = failures };
            });
            Scored += candidates.Length;
            continuations.AddRange(candidates.Where(x => x.Data.Length <= 54 * Width));
            var winner = candidates.OrderBy(x => x.Failures).ThenBy(x => x.Data.Length).First();
            var best = pool.Where(x => x.Failures.HasValue).Append(winner)
                .OrderBy(x => x.Failures).ThenBy(x => x.Data.Length).First();
            low = candidates.MinBy(x => x.Data.Length)!;
            far = candidates.MaxBy(x => x.Changed)!;
            Pools[route] = [.. new[] { best, winner, low, far }.Distinct()];
            return winner;
        }

        private void ObserveParents(int source, List<Parent> parents)
        {
            if (parents.Count == 0) return;
            static int[] Unpack(Parent x) => Expand(MemoryMarshal.Cast<byte, sbyte>(x.Data));
            var best = parents.OrderBy(x => x.Failures).ThenBy(x => x.Data.Length).First();
            int[] first = Unpack(best);
            Graph.Observe(source, first, false);
            // Symmetric multiset difference counts additions and deletions
            // even when the two temporary ranks differ.
            int distance = 0;
            int[]? far = null;
            foreach (var candidate in parents)
            {
                if (candidate == best) continue;
                int[] other = Unpack(candidate);
                int delta = 2 * Changed(first, other) + (other.Length - first.Length) / Width;
                if (delta > distance) { distance = delta; far = other; }
            }
            if (far != null) Graph.Observe(source, far, false);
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
            if (p == 2) InitializeGraph();
            int source = -1;
            int[]? representative = null;
            int[][] seeds;
            if (p == 2 && rank == 47 && visit % 3 != 0)
            {
                // Keep one origin across every segment. Feedback branches
                // from this batch only, never from a historical pool winner.
                (source, representative) = Graph.Select(seed);
                if (representative.Length is < 47 * Width or > 54 * Width)
                    throw new InvalidDataException("Invalid graph start rank");
                seeds = [representative];
            }
            else if (visit % 3 != 0 && pool.Count > 0)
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
            int limit = Math.Min(64, random.Next(3) == 0 ? n + 1 : Math.Max(n, 54));
            if (representative != null) limit = Math.Min(54, limit);
            var initial = new sbyte[seeds.Length * n * Width];
            for (int i = 0; i < seeds.Length; i++)
            {
                Verify(seeds[i], p, den);
                Pack(seeds[i]).CopyTo(initial, i * n * Width);
            }
            var output = ArrayPool<sbyte>.Shared.Rent((count + 32) * 64 * Width);
            var stats = ArrayPool<Stats>.Shared.Rent(count);
            var index = ArrayPool<int>.Shared.Rent(count + 34);
            try
            {
                List<Parent> continuations = [];
                ulong[]? catalogue = p == 2 ? Catalogue(representative) : null;
                ulong[]? knownReturn = null;
                Parent? winner = null;
                for (int segment = 0; segment < 4; segment++)
                {
                    // Three quarters continue uninterrupted. The remaining
                    // quarter branch from the selected sum with independent RNGs.
                    int mode = segment == 0 ? 1 : winner == null ? 2 : 3;
                    int start = winner == null ? n : winner.Data.Length / Width;
                    ReadOnlySpan<sbyte> input = winner == null ? initial : MemoryMarshal.Cast<byte, sbyte>(winner.Data);
                    fixed (sbyte* x = input, y = output)
                    fixed (Stats* z = stats)
                    fixed (int* slots = index)
                    fixed (ulong* known = catalogue)
                    {
                        int inputs = winner == null ? seeds.Length : 1;
                        uint rng = (uint)random.Next();
                        int rc = catalogue == null
                            ? DiscoverWalk(p, start, limit, 1024, mode, count, inputs, rng, x, y, z, out float ms, slots, null)
                            : DiscoverBinary(start, limit, 1024, mode, count, inputs, rng, x, y, z, out ms, slots, known, catalogue.Length / 48);
                        if (rc != 0) throw new InvalidOperationException($"GPU walk error {rc}");
                        KernelMs += ms;
                    }
                    Segments++;
                    if (mode == 3) Reinforced += (count + 3) / 4;
                    int hits = 0;
                    for (int i = 0; i < count; i++)
                    {
                        ref readonly var s = ref stats[i];
                        if (s.Rank < 2 || s.Rank > limit || s.Rank != s.Start + s.Splits - s.Merges ||
                            s.Minimum > s.Rank || (s.Rank <= 47 && s.Hit == 0 && (p != 2 || s.Rank != 47)))
                            throw new InvalidDataException("Walk rank accounting");
                        Flips += s.Flips;
                        Splits += s.Splits;
                        Merges += s.Merges;
                        Rejected += s.Rejected;
                        Minimum = Math.Min(Minimum, s.Minimum);
                        Known += s.Known;
                        hits += s.Hit;
                    }
                    if (index[0] != hits || hits > count) throw new InvalidDataException("Walk hit count");
                    int before = Hits.Count;
                    for (int i = 0; i < hits; i++)
                    {
                        int id = index[33 + i];
                        if ((uint)id >= count || stats[id].Hit != 1 || stats[id].Rank > 47)
                            throw new InvalidDataException("Walk hit index");
                        Inspect(output.AsSpan((32 + i) * 64 * Width, stats[id].Rank * Width), p, den, source);
                        stats[id].Hit = 0;
                    }
                    if (catalogue != null)
                    {
                        int match = index[count + 33];
                        if (match >= 0)
                        {
                            if (match >= catalogue.Length / 48) throw new InvalidDataException("Walk catalogue row");
                            // Prefer the last row across all segments. It can
                            // be a graph start not yet in the raw hit history.
                            if (knownReturn == null || match == catalogue.Length / 48 - 1)
                                knownReturn = catalogue.AsSpan(match * 48 + 1, 47).ToArray();
                        }
                        if (before != Hits.Count && segment < 3) catalogue = Catalogue(representative);
                    }
                    winner = Feedback(route, seeds, den, output, stats, index, continuations);
                }
                if (knownReturn != null)
                    Inspect(Pack(RankBinary.Expand(knownReturn)), p, den, source, sampledKnown: true);
                if (p == 2) ObserveParents(source, continuations);
                Walks += count;
                Visits[route]++;
                Batches++;
            }
            finally
            {
                ArrayPool<sbyte>.Shared.Return(output);
                ArrayPool<Stats>.Shared.Return(stats);
                ArrayPool<int>.Shared.Return(index);
            }
        }
    }
}
