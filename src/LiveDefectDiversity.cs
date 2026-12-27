using System.IO.Compression;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        // Score all lanes, including exact hits, before this inexpensive second
        // pass over finalists. Equal formulas necessarily have equal residuals.
        private static Entry[] Survivors(Population s, IEnumerable<Entry> finalists)
        {
            var selected = new List<Entry>();
            foreach (var e in finalists.OrderBy(e => e.Errors).ThenBy(e => e.Total))
            {
                var same = selected.FindIndex(x => x.Support.AsSpan().SequenceEqual(e.Support));
                if (same < 0)
                {
                    selected.Add(e);
                    continue;
                }
                var other = selected[same];
                if (CanonicalProducts(e.Factors, s.P).AsSpan().SequenceEqual(CanonicalProducts(other.Factors, s.P)))
                    s.GaugeDuplicates++;
                else s.RepeatedSupports++;
            }
            // Preserve separate projection and exploration slots even when
            // Hamming stagnates. A single representative per signed support.
            if (selected.Count <= 24) return [.. selected];
            var priority = selected.Take(8)
                .Concat(selected.Where(e => !e.Demoted).Take(4))
                .Concat(Enumerable.Range(0, 3).SelectMany(a => selected.OrderBy(e => e.Defects[a]).Take(3)))
                .Concat(selected.Where(e => !s.Archive.Contains(e)).TakeLast(3));
            return priority.Concat(selected).Distinct().Take(24).OrderBy(e => e.Errors).ThenBy(e => e.Total).ToArray();
        }

        private static Entry[] DiverseParents(Population s)
        {
            var parents = new List<Entry>();
            var keys = new List<byte[]>();
            foreach (var e in s.Archive)
            {
                if (e.Demoted) continue;
                var key = CanonicalProducts(e.Factors, s.P);
                if (keys.Any(other => Neighbours(key, other))) continue;
                keys.Add(key);
                parents.Add(e);
            }
            return [.. parents];
        }

        // Merge the two sorted multisets, stopping once three terms differ.
        private static bool Neighbours(byte[] a, byte[] b)
        {
            int i = 0, j = 0, matched = 0;
            while (i < a.Length && j < b.Length)
            {
                int cmp = a.AsSpan(i, Width).SequenceCompareTo(b.AsSpan(j, Width));
                if (cmp <= 0) i += Width;
                if (cmp >= 0) j += Width;
                if (cmp == 0) matched += Width;
                if (Math.Max(i, j) - matched > 2 * Width) return false;
            }
            return a.Length - matched <= 2 * Width;
        }

        // The shipped prime.py and symmetry.py controls use the trace convention.
        // Keep the independent starts out of the small-error competition.
        internal void ImportStarts()
        {
            lock (gate)
            {
                var s = Pool(7, 47);
                if (s.Starts.Length != 0) return;
                using var zip = ZipFile.OpenRead("proofs/Matrix-rank47-field-controls.zip");
                List<Entry> entries = [];
                foreach (string name in new[] { "allgpu", "sparse", "groups/D4", "groups/S3xC2" })
                {
                    using var file = zip.GetEntry(name + "/p7.json")!.Open();
                    using var doc = JsonDocument.Parse(file);
                    var row = doc.RootElement;
                    int[] x = row.GetProperty("factors").Deserialize<int[]>()!;
                    if (row.GetProperty("prime").GetInt32() != 7 || x.Length != 47 * Width ||
                        x.AsSpan().ContainsAnyExceptInRange(0, 6)) throw new InvalidDataException(name);
                    entries.Add(Inspect(Pack(x), row.GetProperty("errors").GetInt32(), [], 7));
                }
                s.Starts = [.. entries];
                foreach (var e in entries) QueueWalkSeed(s, e);
            }
        }
    }
}
