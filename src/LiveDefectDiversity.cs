using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        // Score all lanes, including exact hits, before this inexpensive second
        // pass over finalists. Equal formulas necessarily have equal residuals.
        internal static Entry[] Survivors(Population s, IEnumerable<Entry> finalists)
        {
            var distinct = new List<Entry>();
            foreach (var e in finalists.OrderBy(e => e.Errors).ThenBy(e => e.Total))
            {
                var same = distinct.FindIndex(x => x.Support.AsSpan().SequenceEqual(e.Support));
                if (same < 0)
                {
                    distinct.Add(e);
                    continue;
                }
                var other = distinct[same];
                if (Key(e, s.P).AsSpan().SequenceEqual(Key(other, s.P)))
                    s.GaugeDuplicates++;
                else
                    s.RepeatedSupports++;
            }
            var selected = new List<Entry>();
            var traps = s.P == 7
                ? distinct.Where(x => x.Trap).Select(x => Key(x, s.P)).ToArray() : [];
            var retained = new List<byte[]>();
            var changed = new HashSet<ulong>();
            foreach (var candidate in distinct)
            {
                var e = candidate;
                if (s.P == 7 && !e.Trap && e.Errors > 0)
                {
                    var key = Key(e, s.P);
                    bool near = traps.Any(t => Neighbours(key, t)) || OneAway(e, s.P);
                    if (near != e.NearDeletion)
                        e = e with { NearDeletion = near };
                    // Limit similar children even if they change the signed support.
                    // Within a small neighborhood, also quota the actual lost terms.
                    ulong mask = traps.Length > 0 ? LostTerms(traps[0], key) : ulong.MaxValue;
                    if (retained.Any(k => Neighbours(key, k)) ||
                        System.Numerics.BitOperations.PopCount(mask) <= 16 && !changed.Add(mask))
                    {
                        s.ClusterSkips++;
                        continue;
                    }
                    retained.Add(key);
                }
                selected.Add(e);
            }
            if (selected.Count <= 24)
                return [.. selected];
            var priority = selected.Take(8)
                .Concat(selected.Where(e => !e.Demoted).Take(4))
                .Concat(Enumerable.Range(0, 3).SelectMany(a => selected.OrderBy(e => e.Defects[a]).Take(3)))
                .Concat(selected.Where(e => !s.Archive.Any(x => ReferenceEquals(x.Factors, e.Factors))).Take(3));
            return priority.Concat(selected).Distinct().Take(24).OrderBy(e => e.Errors).ThenBy(e => e.Total).ToArray();
        }

        private static Entry[] DiverseParents(Population s)
        {
            var parents = new List<Entry>();
            var keys = new List<byte[]>();
            foreach (var e in s.Archive)
            {
                if (e.Demoted)
                    continue;
                var key = Key(e, s.P);
                if (keys.Any(other => Neighbours(key, other)))
                    continue;
                keys.Add(key);
                parents.Add(e);
            }
            return [.. parents];
        }

        // Entry factors are immutable after admission and belong to one field.
        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Entry, byte[]> Keys = new();
        private static byte[] Key(Entry e, int p) => Keys.GetValue(e, x => CanonicalProducts(x.Factors, p));

        private static ulong LostTerms(byte[] a, byte[] b)
        {
            ulong mask = 0;
            int j = 0;
            for (int i = 0; i < a.Length; i += Width)
            {
                var term = a.AsSpan(i, Width);
                while (j < b.Length && term.SequenceCompareTo(b.AsSpan(j, Width)) > 0)
                    j += Width;
                if (j < b.Length && term.SequenceEqual(b.AsSpan(j, Width)))
                    j += Width;
                else
                    mask |= 1UL << (i / Width);
            }
            return mask;
        }

        internal static bool Neighbours(byte[] a, byte[] b) =>
            System.Numerics.BitOperations.PopCount(LostTerms(a, b)) <= 3;

        // A coarse exploration signal, never a certificate of inequivalence.
        // Bits 0..46 identify changed products in sorted order relative to
        // the best trap. Higher bits distinguish the residual ranks.
        internal static ulong Neighborhood(Entry anchor, Entry candidate)
        {
            ulong value = LostTerms(Key(anchor, 7), Key(candidate, 7));
            for (int a = 0; a < 3; a++)
                value |= (ulong)candidate.ResidualRanks[a] << (47 + 5 * a);
            return value;
        }

        private static bool Independent(Population s, Entry child) => !child.Trap && !OneAway(child, s.P) &&
            !s.Archive.Any(t => t.Trap && System.Numerics.BitOperations.PopCount(
                LostTerms(Key(t, s.P), Key(child, s.P))) < 7);

        private static void ImproveStart(Population s, int k, Entry child)
        {
            if (child.Errors == 0 || child.Errors >= s.Starts[k].Errors || !Independent(s, child))
                return;
            s.Starts[k] = child;
            s.IslandGains++;
        }

        internal void ReturnStart(int k, int[] x, int errors)
        {
            lock (gate)
            {
                var s = Pool(7, x.Length / Width);
                ImproveStart(s, k, Inspect(Pack(x), errors, [], 7));
            }
        }

        internal void Protect(string name, int[] x, int errors, bool queue = true)
        {
            if (errors <= 0 || x.Length is not (47 * Width or 46 * Width) || !HasProducts(x))
                return;
            lock (gate)
            {
                var s = Pool(7, x.Length / Width);
                var child = Inspect(Pack(x), errors, [], 7);
                int k = Array.IndexOf(s.StartNames, name);
                if (k >= 0)
                    ImproveStart(s, k, child);
                else if (errors <= (s.Rank == 46 ? 64 : 20) && Independent(s, child))
                {
                    s.StartNames = [.. s.StartNames, name];
                    s.Starts = [.. s.Starts, child];
                    if (queue)
                        QueueWalkSeed(s, child);
                }
            }
        }

        // The shipped prime.py and symmetry.py controls use the trace convention.
        // Keep the independent starts out of the small-error competition.
        internal void ImportStarts()
        {
            lock (gate)
            {
                var s = Pool(7, 47);
                if (s.StartNames.Length == 0)
                    s.StartNames = ["allgpu", "sparse", "groups/D4", "groups/S3xC2"];
                if (s.Starts.Length != 0)
                {
                    if (s.StartNames.Length != s.Starts.Length)
                        throw new InvalidDataException("Field start labels");
                    return;
                }
                List<Entry> entries = [];
                foreach (string name in s.StartNames)
                {
                    using var file = File.OpenRead($"fixtures/field/{name}/p7.json");
                    using var doc = JsonDocument.Parse(file);
                    var row = doc.RootElement;
                    int[] x = row.GetProperty("factors").Deserialize<int[]>()!;
                    if (row.GetProperty("prime").GetInt32() != 7 || x.Length != 47 * Width ||
                        x.AsSpan().ContainsAnyExceptInRange(0, 6))
                        throw new InvalidDataException(name);
                    entries.Add(Inspect(Pack(x), row.GetProperty("errors").GetInt32(), [], 7));
                }
                s.Starts = [.. entries];
                foreach (var e in entries)
                    QueueWalkSeed(s, e);
            }
        }
    }
}
