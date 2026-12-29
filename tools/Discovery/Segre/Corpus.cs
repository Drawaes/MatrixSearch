using System.Diagnostics;
using System.Text.Json;

partial class Search
{
    void ReferenceRun()
    {
        var target = Target();
        var x = Reference();
        for (int l = 0; l < 3; l++, x = Turn(x))
        {
            var sw = Stopwatch.StartNew();
            var m = x.Select(Pair).ToArray();
            Require(Rank(m, 256) == 48 && x.All(t => !Zero(t.A)));
            int rank = MinorRank(m, false, out _);
            double minorMs = sw.Elapsed.TotalMilliseconds;
            sw.Restart();
            var boxes = Boxes(x).ToArray();
            var extras = boxes.Sum(k => Alternatives(x, k).Count());
            double boxMs = sw.Elapsed.TotalMilliseconds;
            sw.Restart();
            var counts = new int[48][];
            int examples = 0;
            for (int j = 0; j < 48; j++)
            {
                var del = x.Where((_, i) => i != j).ToArray();
                // Appending the missing pair gives a basis, whose coefficients
                // are exactly the A factors of the complete formula.
                var c = Range(16).Select(a => del.Select(t => t.A[a]).Append(x[j].A[a]).ToArray()).ToArray();
                var circuits = Circuits(c).ToArray();
                counts[j] = Range(3).Select(i => circuits.Count(k => k.Length == i + 1)).ToArray();
                if (rank == 1128 || j == 47)
                {
                    Require(Project(del, target).span.Length == 48);
                    foreach (var k in circuits)
                    {
                        var (r, y) = End(del, target, k, p == 101 ? 2 : 3, rank == 1128 ? m : null);
                        if (y != null)
                            Save($"reference-hit-{p}-{l}-{examples}", y);
                        Require(!r.Hit);
                        examples++;
                    }
                }
            }
            Log("reference", new
            {
                l,
                rank,
                minorMs,
                boxes = Histogram(boxes),
                extras,
                boxMs,
                counts,
                examples,
                totals = Range(3).Select(i => counts.Sum(v => v[i])).ToArray(),
                ms = sw.Elapsed.TotalMilliseconds
            });
        }
    }
    void Sample(string name, IEnumerable<Term[]> seeds)
    {
        var sw = Stopwatch.StartNew();
        int full = 0, dependent = 0, hits = 0, solves = 0, scans = 0, rewrites = 0;
        var units = new HashSet<string>();
        var rewritesByDefect = new int[17];
        var distinct = new HashSet<string>();
        var nontrivial = 0;
        var changes = new int[7];
        var sizes = new int[7];
        var hist = new int[17];
        var target = Target();
        foreach (var seed in seeds)
        {
            var x = seed;
            for (int i = 0; i < 3; i++, x = Turn(x))
            {
                var m = x.Select(Pair).ToArray();
                if (Rank(m, 256) < x.Length)
                { dependent++; continue; }
                full++;
                units.Add(string.Join(";", m.Select(Line).Order(StringComparer.Ordinal)));
                var (span, c) = Project(x, target);
                int d = span.Length - x.Length;
                hist[d]++;
                if (d == 0)
                {
                    Solve(m, target);
                    solves++;
                    if (p != 2)
                        Save($"exact-{name}-{p}-{full}", Solve(m, target));
                }
                if (d == 1)
                    foreach (var k in Circuits(c))
                    {
                        var (r, y) = End(x, target, k, p == 101 ? 2 : 3);
                        scans++;
                        if (r.Hit)
                        { Save($"hit-{name}-{p}-{full}-{hits}", y!); hits++; }
                    }
                var boxes = Boxes(x).ToArray();
                if (boxes.Length == 0)
                    continue;
                var eval = Evaluate(x);
                foreach (var ids in boxes)
                {
                    sizes[ids.Length]++;
                    foreach (var v in Alternatives(x, ids))
                    {
                        var y = Rewrite(x, ids, v, eval);
                        rewrites++;
                        rewritesByDefect[d]++;
                        var cf = Coords(Tagged(ids.Select(j => Pair(x[j])).ToArray()), v);
                        int support = cf.Count(z => z != 0);
                        changes[support]++;
                        if (support >= 3)
                            nontrivial++;
                        distinct.Add(string.Join(";", y.Select(Pair).Select(Line).Order(StringComparer.Ordinal)));
                        Require(Project(y, target).span.Length == span.Length);
                    }
                }
            }
        }
        Log(name, new { full, dependent, hist, solves, sizes, rewrites, rewritesByDefect, changes, nontrivial, uniqueInputs = units.Count, uniqueOutputs = distinct.Count, scans, hits, ms = sw.Elapsed.TotalMilliseconds });
    }
    void Corpus()
    {
        if (p == 2)
        {
            var x = Binary();
            Require(Diff(Evaluate(x), Target()) == 0);
            Sample("binary", [x]);
            for (int l = 0; l < 3; l++, x = Turn(x))
            {
                var timer = Stopwatch.StartNew();
                var rank = MinorRank(x.Select(Pair).ToArray(), false, out var alt);
                if (alt != null)
                {
                    var target = Target();
                    var seeds = new List<int[]>();
                    var defects = new List<int[]>();
                    for (int j = 0; j < 47; j++)
                    {
                        var ids = Range(47).OrderBy(i => i != j).ToArray();
                        var v = Rewrite(x, ids, alt, target);
                        Require(l == 2 && v.All(t => !Zero(t.A)));
                        // Restore A,B,C order and independently check each XOR.
                        var flat = Turn(v).SelectMany(t => t.A.Concat(t.B).Concat(t.C)).ToArray();
                        for (int q = 0; q < 4096; q++)
                        {
                            int value = 0;
                            for (int i = 0; i < 2256; i += 48)
                                value ^= flat[i + q / 256] & flat[i + 16 + q / 16 % 16] & flat[i + 32 + q % 16];
                            Require(value == target[q / 256][q % 256]);
                        }
                        seeds.Add(flat);
                        var d = new List<int>();
                        foreach (int prime in new[] { 5, 101 })
                        {
                            var f = new Search(prime);
                            for (int i = 0; i < 3; i++, v = Turn(v))
                            {
                                var pairs = v.Select(f.Pair).ToArray();
                                d.Add(f.Rank(pairs.Concat(target), 256) - f.Rank(pairs, 256));
                            }
                        }
                        defects.Add(d.ToArray());
                    }
                    Log("binary-global", new { l, count = seeds.Count, minD = defects.SelectMany(t => t).Min() });
                    Save("binary", new { l, alt, seeds, defects });
                }
                Log("binary-minors", new { l, rank, ms = timer.Elapsed.TotalMilliseconds });
            }
            return;
        }
        Sample("cuts", File.ReadLines("src/RankCutStarts.txt").Select(s => Read(s.Select(c => c == '2' ? p - 1 : c - '0').ToArray())));
        using var json = JsonDocument.Parse(File.ReadAllBytes($"results/discovery-audit/Gpu/pilot/search-{p}-47-True.json"));
        Sample("parents", json.RootElement.GetProperty("parents").Deserialize<int[][]>()!.Select(Read));
    }
}

