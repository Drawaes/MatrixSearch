using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Data.Sqlite;
using static RankGpu;
using static RankGpu.LiveQuotient;

internal static unsafe class WideChecks
{
    private static void Require(bool condition, string what)
    {
        if (!condition)
            throw new InvalidDataException(what);
    }

    // Build all sixteen rows independently of the subset join and device implementation.
    private static bool One(ulong[] words, int axis, ulong mask)
    {
        int u = (axis + 1) % 3 * 16, v = (axis + 2) % 3 * 16, first = 0;
        for (int j = 0; j < 16; j++)
        {
            int row = 0;
            for (ulong m = mask; m != 0; m &= m - 1)
            {
                ulong x = words[BitOperations.TrailingZeroCount(m)];
                if (((x >> (u + j)) & 1) != 0)
                    row ^= (ushort)(x >> v);
            }
            if (row == 0)
                continue;
            if (first != 0 && row != first)
                return false;
            first = row;
        }
        return first != 0;
    }

    private static void CheckDrops(ulong[] seed)
    {
        // Split the first leg. The two children now share both other
        // factors. Pivoting on either shared factor must undo the split.
        ulong v = (ushort)seed[0] == 1 ? 2UL : 1UL;
        var x = PairCircuit.Apply(seed, new("split", 0, 0, Mask: v));
        int i = Array.IndexOf(x, seed[0] ^ v), j = Array.IndexOf(x, (seed[0] & ~65535UL) | v);
        ulong mask = (1UL << i) | (1UL << j);
        foreach (int pivot in new[] { i, j })
            Require(PairCircuit.Apply(x, new("exchange", 1, pivot, Mask: mask)).SequenceEqual(seed), "duplicate leg drop");
        CheckContinuation(x);
        try
        {
            PairCircuit.Apply(x, new("collapse", 1, i, Mask: mask));
            throw new Exception("Accepted nonzero relation");
        }
        catch (InvalidDataException) { }

        // A second split creates a three-column kernel. At two pivots
        // both the replaced product and one other free leg disappear.
        ulong w = (ushort)(x[j] >> 16) == 1 ? 2UL : 1UL;
        var y = PairCircuit.Apply(x, new("split", 1, j, Mask: w));
        var moves = PairCircuit.Collapses(y).Where(m => m.Axis == 0 && BitOperations.PopCount(m.Mask) == 3).ToArray();
        var ends = moves.Select(m => PairCircuit.Apply(y, m)).ToArray();
        foreach (var end in ends)
            PairCircuit.Check(end);
        Require(ends.Any(e => e.Length == 48) && ends.Count(e => e.SequenceEqual(seed)) >= 2, "coordinated reduction");
    }

    public static void CheckContinuation(ulong[] terms)
    {
        var masks = Enumerable.Range(0, 3).Select(a => ExactSupports.Find(terms, a)).ToArray();
        int total = masks.Sum(axis => axis.Sum(BitOperations.PopCount));
        var pass = Explore(new(1, terms), masks, 0);
        Require(total > PivotBudget && pass.Pivots == PivotBudget && pass.Remaining == total - PivotBudget,
            $"expected partial parent, got {total} pivots");
        int done = pass.Pivots;
        while (pass.Remaining > 0)
        {
            var previous = pass.Visited.ToArray();
            pass = Explore(new(1, terms, pass.Packed, pass.Visited), [], 0);
            done += pass.Pivots;
            Require(pass.Pivots > 0 && pass.Remaining == total - done && previous.Zip(pass.Visited)
                .All(pair => (pair.First & pair.Second) == pair.First), "non-monotone coverage");
        }
        Require(pass.Visited.SequenceEqual(pass.Packed.Select(w => w & CircuitSupports.All)), "incomplete continuation");
        Console.WriteLine($"Exhausted {done} pivots across direct and cached passes.");
    }

    public static void CheckCoverage(ulong[] terms)
    {
        var words = Enumerable.Range(0, 3).SelectMany(a => ExactSupports.Find(terms, a)
            .Select(m => m | ((ulong)a << 48))).Order().ToArray();
        int total = words.Sum(w => BitOperations.PopCount(w & CircuitSupports.All));
        var r = new Expansion(new(1, terms, words), "", words);
        var widths = words.Select(w => BitOperations.PopCount(w & CircuitSupports.All)).Distinct().ToArray();
        var first = Balanced(r, new Random(7), widths.Length).ToArray();
        Require(first.Select(p => BitOperations.PopCount(words[p.Slot] & CircuitSupports.All)).Distinct().Count() == widths.Length,
            "width starvation");
        foreach (var (slot, pivot) in first)
            r.Visited[slot] |= 1UL << pivot;
        var resumed = Explore(new(1, terms, words, r.Visited), [], 0);
        Require(resumed.Pivots == total - first.Length && resumed.Remaining == 0, "repeated pivot");
        Require(resumed.Visited.SequenceEqual(words.Select(w => w & CircuitSupports.All)), "wrong visited mask");
        Require(Explore(new(1, terms, words, resumed.Visited), [], 0).Pivots == 0, "revisited exhausted parent");
        r.Visited[0] |= 1UL << 48;
        try
        {
            Explore(new(1, terms, words, r.Visited), [], 0);
            throw new Exception("Accepted invalid visited mask");
        }
        catch (InvalidDataException) { }
    }

    private static void CheckLegacyCache(ulong[] terms)
    {
        string folder = Directory.CreateDirectory(Path.Combine("tmp", "pivot-" + Guid.NewGuid().ToString("N"))).FullName;
        var walk = new LiveWalk();
        walk.InitializeGraph();
        using var graph = walk.Graph;
        graph.Open(folder);
        graph.Observe(-1, RankBinary.Expand(terms), false);
        using var db = new SqliteConnection(new SqliteConnectionStringBuilder
        {
            DataSource = Path.Combine(folder, "quotient.sqlite"),
            Pooling = false
        }.ToString());
        db.Open();
        using var cmd = db.CreateCommand();
        ulong[] words = Enumerable.Range(0, 3).SelectMany(a => ExactSupports.Find(terms, a)
            .Select(m => m | ((ulong)a << 48))).Order().ToArray();
        cmd.CommandText = """
            CREATE TABLE wide_queue(id INTEGER PRIMARY KEY,depth INTEGER,visits INTEGER DEFAULT 0,complete INTEGER DEFAULT 0);
            INSERT INTO wide_queue SELECT id,3,2,1 FROM vertices WHERE r=48;
            CREATE TABLE exact_roots(id INTEGER PRIMARY KEY,supports INTEGER,exits INTEGER,masks BLOB);
            INSERT INTO exact_roots SELECT id,$n,0,$m FROM wide_queue;
            """;
        cmd.Parameters.AddWithValue("$n", words.Length);
        cmd.Parameters.AddWithValue("$m", MemoryMarshal.AsBytes(words.AsSpan()).ToArray());
        cmd.ExecuteNonQuery();
        cmd.Parameters.Clear();
        void Batch(int round)
        {
            graph.WideTick(round, false, walk.Pending);
            graph.WideTick(round, true, walk.Pending);
        }
        Batch(0);
        Require(graph.CachedPasses == 1 && graph.CachedPivots == words.Sum(w => BitOperations.PopCount(w & CircuitSupports.All))
            && graph.WideRoots == 0 && graph.ExactSupportsFound == 0 && graph.DeviceFallbacks == 0, "cached enumeration");
        cmd.CommandText = "SELECT visited FROM pivot_coverage WHERE remaining=0";
        var visited = MemoryMarshal.Cast<byte, ulong>((byte[])cmd.ExecuteScalar()!).ToArray();
        Require(visited.SequenceEqual(words.Select(w => w & CircuitSupports.All)), "persisted coverage");
        long exits = graph.WideExits, pivots = graph.WidePivots;
        Batch(48);
        Require(graph.CachedPasses == 1 && graph.WidePivots == pivots && exits > 0, "exhausted cached parent");
        visited[0] &= visited[0] - 1;
        cmd.CommandText = "UPDATE pivot_coverage SET visited=$v,remaining=1";
        cmd.Parameters.AddWithValue("$v", MemoryMarshal.AsBytes(visited.AsSpan()).ToArray());
        cmd.ExecuteNonQuery();
        Batch(96);
        Require(graph.CachedPasses == 2 && graph.WidePivots == pivots + 1 && graph.WideExits == exits, "partial cache resume");
        cmd.Parameters.Clear();
        cmd.CommandText = "SELECT visits FROM wide_queue";
        Require((long)cmd.ExecuteScalar()! == 2, "changed completed queue entry");
        Console.WriteLine("Legacy cache, exact masks, partial resume and duplicate suppression passed.");
    }

    private static void Main(string[] args)
    {
        bool cpu = args.Contains("--cpu");
        if (cpu)
        {
            args = args.Where(a => a != "--cpu").ToArray();
            NativeLibrary.SetDllImportResolver(typeof(RankGpu).Assembly, (name, _, _) =>
                name == "matrix_circuits" ? throw new DllNotFoundException("CPU control") : IntPtr.Zero);
        }
        var doc = JsonDocument.Parse(File.ReadAllBytes("proofs/binary-circuit-3-4.json"));
        ulong[] terms = doc.RootElement.GetProperty("Vertex172").Deserialize<ulong[]>()!;
        CheckDrops(doc.RootElement.GetProperty("Class3").Deserialize<ulong[]>()!);
        CheckCoverage(terms);
        CheckLegacyCache(terms);
        long compared = 0;
        for (int axis = 0; axis < 3; axis++)
        {
            ulong[] masks = CircuitSupports.Generate(terms, axis, 6342);
            Require(masks.Length > 18473 && masks.SequenceEqual(CircuitSupports.Generate(terms, axis, 6342)), "deterministic join");
            Require(masks.Distinct().Count() == masks.Length, "duplicate mask");
            Require(masks.Count(m => BitOperations.PopCount(m) >= 45) == 18473, "incomplete dense support set");
            ulong[] expected = masks.Where(m => One(terms, axis, m)).ToArray();
            var exact = ExactSupports.Find(terms, axis).ToHashSet();
            Require(masks.All(m => exact.Contains(m) == One(terms, axis, m)), "exact enumeration vs independent row test");
            for (int trial = 0; trial < 6; trial++)
            {
                var small = terms.Skip(trial).Take(14).ToArray();
                var check = ExactSupports.Find(small, axis);
                var brute = Enumerable.Range(1, (1 << 14) - 1).Select(m => (ulong)m)
                    .Where(m => BitOperations.PopCount(m) >= 2 && One(small, axis, m));
                Require(check.ToHashSet().SetEquals(brute), "14-term enumeration");
            }
            if (!cpu)
            {
                var actual = LiveCircuitDevice.Search(terms, axis, masks);
                Require(expected.SequenceEqual(actual.Masks), "CPU/GPU disagreement");
            }
            if (axis == 2)
                Require(expected.Contains(CircuitSupports.All ^ 8UL), "lost 3->4 exchange");
            compared += masks.Length;
        }
        Console.WriteLine(cpu ? $"{compared} CPU rank decisions checked." : $"{compared} CPU and GPU rank decisions agree.");
        var walk = new LiveWalk();
        walk.InitializeGraph();
        string folder = Directory.CreateDirectory(Path.Combine("tmp", "wide-" + Guid.NewGuid().ToString("N"))).FullName;
        walk.Graph.Open(folder);
        walk.Graph.Observe(-1, RankBinary.Expand(terms), false);
        if (args.Length != 0)
        {
            using var db = new SqliteConnection(new SqliteConnectionStringBuilder
            {
                DataSource = args[0],
                Pooling = false,
                Mode = SqliteOpenMode.ReadOnly
            }.ToString());
            db.Open();
            using var q = db.CreateCommand();
            q.CommandText = """
                SELECT f FROM vertices v
                JOIN witnesses w ON w.b=v.id
                WHERE w.reverse=1 AND v.r=48 AND length(w.steps)>=11
                ORDER BY v.id LIMIT 192
                """;
            using var reader = q.ExecuteReader();
            while (reader.Read())
            {
                var x = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>((byte[])reader[0]).ToArray();
                walk.Graph.Observe(-1, RankBinary.Expand(x), false);
            }
        }
        long rows = walk.Graph.Archived[48];
        void Batch(int round)
        {
            walk.Graph.WideTick(round, false, walk.Pending);
            walk.Graph.WideTick(round, true, walk.Pending);
        }
        // An old sampled visit cannot stand in for an exhaustive check.
        string cs = new SqliteConnectionStringBuilder { DataSource = Path.Combine(folder, "quotient.sqlite"), Pooling = false }.ToString();
        using var archive = new SqliteConnection(cs);
        archive.Open();
        using var cmd = archive.CreateCommand();
        cmd.CommandText = """
            CREATE TABLE IF NOT EXISTS wide_queue(id INTEGER PRIMARY KEY,depth INTEGER,visits INTEGER DEFAULT 0);
            INSERT OR IGNORE INTO wide_queue SELECT id,3,1 FROM vertices WHERE r=48;
            """;
        cmd.ExecuteNonQuery();
        long Count(string sql)
        {
            cmd.CommandText = sql;
            return (long)cmd.ExecuteScalar()!;
        }
        for (int i = 0; i < (rows + 31) / 32; i++)
            Batch(48 * i);
        var g = walk.Graph;
        Console.WriteLine($"Widths {string.Join(", ", g.PivotWidths.Select((n, i) => (n, i)).Where(x => x.n > 0).Select(x => $"{x.i}={x.n}"))}, drops={g.DuplicateDrops}, relations={g.RelationDrops}");
        Console.WriteLine($"roots={g.WideRoots} pivots={g.WidePivots}, extended={g.ExtendedPivots}, triples={g.TriplePivots}, chains={g.ChainAttempts}, exits after chains={g.ChainExits}, chain-only destinations={g.ChainOnly}, max depth={g.LongestChain}, verified supports={g.ExactSupportsFound}, device={g.ExactDeviceMs:F1}ms fallbacks={g.DeviceFallbacks}, expansion={g.ExpansionMs:F1}ms cache={g.CacheMs:F1}ms, exits={g.WideExits}, escapes={g.Escapes}, new profiles={g.NewSpanProfiles}, novel endpoints={g.NewEndpoints}");
        Require(g.WideRoots >= rows && g.ExactSupportsFound > 0 && g.WideExits > 0, "incomplete wide batch");
        Require(g.WidePivots > 0 && g.RankOneSupports > 0, "missing exchange");
        Require(g.PivotWidths.Sum() == g.WidePivots && g.PivotWidths[3] == g.TriplePivots, "pivot histogram");
        Require(g.PivotWidths[47] >= 47 && g.DuplicateDrops > 0, "dense support or duplicate leg omitted");
        if (rows > 100)
        {
            Require(g.ExtendedPivots > 0 && g.NoLocalRoots > 0 && g.TriplePivots > 0, "no extended search");
            Require(g.ChainAttempts > 0 && g.LongestChain >= 3 && g.ChangedSpaces > 0, "no chains");
        }
        Require(Count("SELECT count(*) FROM exact_roots") == g.WideRoots, "cache size");
        Require(Count("SELECT count(*) FROM pivot_coverage") == g.WideRoots, "coverage size");
        Require(Count("SELECT count(*) FROM exact_roots WHERE length(masks)<>8*supports") == 0, "mask length");
        Require(Count("SELECT count(*) FROM wide_queue WHERE visits<>2 AND depth=3") == 0, "missed legacy root");
        cmd.CommandText = """
            SELECT v.f,e.masks FROM vertices v JOIN exact_roots e ON v.id=e.id ORDER BY v.id LIMIT 32
            """;
        using (var rd = cmd.ExecuteReader())
            while (rd.Read())
            {
                var x = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>((byte[])rd[0]).ToArray();
                Array.Sort(x);
                var cached = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>((byte[])rd[1]).ToArray();
                var reference = Enumerable.Range(0, 3).SelectMany(a => ExactSupports.Find(x, a).Select(m => m | ((ulong)a << 48))).Order();
                Require(cached.SequenceEqual(reference), "cached support set");
            }
        cmd.CommandText = """
            SELECT v.f,t.f,p.steps,p.n FROM exact_paths p JOIN vertices v ON p.a=v.id
            JOIN vertices t ON p.b=t.id ORDER BY p.n DESC LIMIT 128
            """;
        using (var rd = cmd.ExecuteReader())
            while (rd.Read())
            {
                var x = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>((byte[])rd[0]).ToArray();
                var y = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>((byte[])rd[1]).ToArray();
                Array.Sort(x);
                var moves = JsonSerializer.Deserialize<PairCircuit.Move[]>(rd.GetString(2))!;
                Require(moves.Count(m => m.Kind == "exchange") == rd.GetInt32(3), "path depth");
                foreach (var step in moves)
                    x = PairCircuit.Apply(x, step);
                PairCircuit.Check(x);
                Require(new LiveEquivalence(RankBinary.Expand(x)).Equivalent(new LiveEquivalence(RankBinary.Expand(y))), "wrong endpoint");
            }
        for (int i = 0; i < 15; i++)
            g.Select(i);
        Require(g.WalkSpanProfiles > 0, "no resident profile");
        Require(g.SpanStarts > 0, "no profile selection");
        g.Dispose();
        var frozen = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(walk))!;
        frozen.InitializeGraph();
        frozen.Graph.Open(folder);
        frozen.Graph.WideTick(99999, false, frozen.Pending);
        frozen.Graph.WideTick(99999, true, frozen.Pending);
        Require(frozen.Graph.WideRoots >= g.WideRoots && Count("SELECT count(*) FROM exact_roots") == frozen.Graph.WideRoots, "resume");
        Require(Count("SELECT count(*) FROM wide_queue WHERE visits>2") == 0, "resurveyed completed parent");
        frozen.Graph.Dispose();
        Console.WriteLine("Span-guided selection and checkpoint restart passed.");
    }
}
