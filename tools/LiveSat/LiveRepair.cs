using System.Diagnostics;
using Google.OrTools.Sat;

internal static class LiveRepair
{
    // Requests have three little-endian Int32s and one byte per coefficient.
    // Wire field -2 opts into an F2 reply followed by a byte count and
    // up to four verified low-bit vectors. Ordinary field codes retain the
    // fixed-size response for existing callers.
    internal static int Serve()
    {
        using var input = new BinaryReader(Console.OpenStandardInput());
        using var output = Console.OpenStandardOutput();
        var binary = new BinaryRepair();
        try
        {
            while (true)
            {
                int wire = input.ReadInt32(), seed = input.ReadInt32(), budget = input.ReadInt32();
                if (wire is -10007 or -10011 or -10013)
                {
                    output.Write(LoopRepair.Solve(input, -wire - 10000, seed, budget));
                    output.Flush();
                    continue;
                }
                bool extended = wire == -2;
                int p, rank;
                if (extended) { p = 2; rank = 47; }
                else if (wire <= -100) { rank = (-wire) / 100; p = (-wire) % 100; }
                else if (wire < 0) { rank = 46; p = -wire; }
                else { rank = 47; p = wire; }
                if (rank is < 40 or > 47 || (p == 2 && rank != 47) || p is not (2 or 3 or 5 or 7 or 11 or 13) || budget <= 0)
                    throw new InvalidDataException("Invalid LiveSat request");
                byte[] bytes = new byte[rank * 48];
                input.BaseStream.ReadExactly(bytes);
                if (bytes.Any(v => v >= p))
                    throw new InvalidDataException("Invalid LiveSat request");
                var original = Array.ConvertAll(bytes, v => (int)v);
                List<int[]> variants = [];
                var x = p == 2
                    ? binary.Search(original, Target, Residual(original, 2), new Random(seed), Stopwatch.StartNew(), budget, variants)
                    : SearchOdd(original, p, seed, budget);
                output.Write(Array.ConvertAll(x, v => checked((byte)v)));
                if (extended)
                {
                    output.WriteByte(checked((byte)variants.Count));
                    foreach (var y in variants) output.Write(Array.ConvertAll(y, v => checked((byte)v)));
                }
                output.Flush();
            }
        }
        catch (EndOfStreamException) { return 0; }
        catch (Exception e)
        {
            Console.Error.WriteLine(e);
            return 1;
        }
    }

    private static readonly int[] Target = Enumerable.Range(0, 4096).Select(u =>
        (u >> 8 & 3) == (u >> 6 & 3) && (u >> 4 & 3) == (u >> 2 & 3) && (u >> 10) == (u & 3) ? 1 : 0).ToArray();

    private static int[] Residual(int[] x, int p)
    {
        int[] d = (int[])Target.Clone();
        for (int u = 0; u < d.Length; u++)
        {
            for (int t = 0; t < x.Length; t += 48)
                d[u] -= x[t + (u >> 8)] * x[t + 16 + (u >> 4 & 15)] * x[t + 32 + (u & 15)];
            d[u] = (d[u] % p + p) % p;
        }
        return d;
    }

    private static int[] SearchOdd(int[] original, int p, int seed, int budget)
    {
        var watch = Stopwatch.StartNew();
        var rng = new Random(seed);
        int[] current = original;
        int[] residual = Residual(current, p);
        int score = residual.Count(d => d != 0);
        if (score == 1 && budget > 15) return Plateau(current, residual, p, rng, watch, budget);
        if (score > 1 && budget >= 250)
        {
            (current, score) = Basis.Change(current, score, rng, p, y => Residual(y, p).Count(d => d != 0));
            residual = Residual(current, p);
            if (Audit.Check("live", current, p) != score) throw new InvalidDataException("Invalid basis change");
        }
        // Limit each client's share with four concurrent field clients.
        int capacity = Math.Clamp(Environment.ProcessorCount / 4, 1, 4);
        if (score > 1 && watch.ElapsedMilliseconds + 20 < budget / 2)
        {
            int lanes = Math.Min(capacity, 3);
            var results = new (int[] Value, int[] Residual, int Score)[lanes];
            var seeds = Enumerable.Range(0, lanes).Select(_ => rng.Next()).ToArray();
            int done = 0;
            Parallel.For(0, lanes, lane =>
            {
                var random = new Random(seeds[lane]);
                var y = current;
                var d = residual;
                int count = score, axis = lane;
                while (count > 1 && Volatile.Read(ref done) == 0 && watch.ElapsedMilliseconds + 15 < budget / 2)
                {
                    var cells = Enumerable.Range(0, d.Length).Where(u => d[u] != 0).ToArray();
                    random.Shuffle(cells);
                    int slice = axis * 16 + (cells[0] >> (8 - 4 * axis) & 15);
                    var patch = Window(y, d, p, cells[0], cells, random.Next(8, 13), random, slice);
                    axis = (axis + random.Next(1, 3)) % 3;
                    long limit = Math.Min(budget / 2, watch.ElapsedMilliseconds + 300);
                    var trial = Solve(patch, random.Next(), watch, limit, out _);
                    if (trial == null) continue;
                    var next = Residual(trial, p);
                    int improved = next.Count(v => v != 0);
                    if (improved >= count) throw new InvalidDataException("Invalid slice assignment");
                    (y, d, count) = (trial, next, improved);
                    if (count <= 1) Volatile.Write(ref done, 1);
                }
                results[lane] = (y, d, count);
            });
            (current, residual, score) = results.MinBy(r => r.Score);
            if (Audit.Check("live", current, p) != score) throw new InvalidDataException("Invalid slice result");
        }
        while (score > 1 && watch.ElapsedMilliseconds + 15 < budget)
        {
            var errors = Enumerable.Range(0, 4096).Where(u => residual[u] != 0).ToArray();
            rng.Shuffle(errors);
            int focus = errors[0];
            int size = rng.Next(8, 13);
            var patch = Window(current, residual, p, focus, errors, size, rng, -1);
            long remaining = budget - watch.ElapsedMilliseconds;
            int workers = Math.Min(capacity, remaining >= 900 ? 4 : remaining >= 350 ? 2 : 1);
            var candidate = Solve(patch, rng.Next(), watch, budget, out _, workers);
            if (candidate == null) continue;
            var next = Residual(candidate, p);
            int count = next.Count(d => d != 0);
            if (count >= score || Audit.Check("live", candidate, p) != count)
                throw new InvalidDataException("Invalid CP-SAT assignment");
            current = candidate;
            residual = next;
            score = count;
        }
        return current;
    }

    private static int[] Plateau(int[] x, int[] residual, int p, Random rng, Stopwatch watch, int budget)
    {
        var neighbors = Deletion.Neighbors(x, residual, p, rng);
        // Repeated deletions with identical incidence counts are poor seeds.
        // Keep a bounded coordinated and exact probe on the original parent.
        if (neighbors.Count == 0) budget = Math.Min(budget, Math.Max(200, budget / 4));
        // Prefer sparse neighborhoods without always visiting the same deletion.
        int[] best = neighbors.Take(4).MinBy(y => y.Count(v => v != 0)) ?? x;
        int[] current = best;
        int index = 0;
        for (int round = 0; watch.ElapsedMilliseconds + 20 < budget; round++)
        {
            int[] d = Residual(current, p);
            int focus = Array.FindIndex(d, v => v != 0);
            if (focus < 0 || d.Count(v => v != 0) != 1) throw new InvalidDataException("Invalid deletion");
            bool move = round % 2 == 0;
            var patch = Window(current, d, p, focus, [focus], rng.Next(8, 13), rng, -1, move);
            // Alternate coordinated changes that can relocate the error with
            // full trilinear solves requiring all 4096 equations to hold.
            long deadline = Math.Min(budget, watch.ElapsedMilliseconds + Math.Max(50, budget / (move ? 7 : 3)));
            var candidate = Solve(patch, rng.Next(), watch, deadline, out _);
            if (candidate != null)
            {
                int count = Audit.Check("live", candidate, p);
                if (count == 0) return candidate;
                if (count != 1 || !move || Residual(candidate, p)[focus] != 0)
                    throw new InvalidDataException("Invalid plateau move");
                current = best = candidate;
            }
            else if (!move)
            {
                current = round % 6 == 1 || neighbors.Count == 0 ? x : neighbors[index++ % neighbors.Count];
            }
        }
        if (Audit.Check("live", best, p) != 1) throw new InvalidDataException("Invalid plateau result");
        return best;
    }

    private sealed record Patch(Template Model, int[] Parent, int[] Terms, int Slice, int Score,
        bool[]? Editable, int Focus);

    private static Patch Window(int[] x, int[] residual, int p, int focus, int[] errors, int size, Random rng,
        int slice, bool move = false)
    {
        int[] order = Enumerable.Range(0, x.Length / 48).Select(t => t * 48).ToArray();
        rng.Shuffle(order);
        int Match(int t, int u) => Math.Sign(x[t + (u >> 8)]) +
            Math.Sign(x[t + 16 + (u >> 4 & 15)]) + Math.Sign(x[t + 32 + (u & 15)]);
        // Prefer products already covering two or three coordinates. Include
        // unrelated terms as well, especially for a single-cell deletion.
        int[] terms = order.OrderByDescending(t => Match(t, focus) + rng.NextDouble() * 1.5)
            .Take(size - 2).ToArray();
        terms = terms.Concat(order.Except(terms).Take(2)).ToArray();
        int[] start = terms.SelectMany(t => x[t..(t + 48)]).ToArray();
        bool[] mask = Array.ConvertAll(start, v => v != 0);
        bool[]? editable = move ? new bool[start.Length] : null;
        void Open(int t, int u)
        {
            mask[t + (u >> 8)] = mask[t + 16 + (u >> 4 & 15)] = mask[t + 32 + (u & 15)] = true;
        }
        for (int i = 0; i < size; i++)
        {
            if (slice >= 0)
            {
                Array.Clear(mask, 48 * i + slice / 16 * 16, 16);
                mask[48 * i + slice] = true;
                continue;
            }
            Open(48 * i, focus);
            if (editable != null)
            {
                // Couple neighboring products by opening a common support in
                // each leg, including both insertions and possible erasures.
                for (int leg = 0; leg < 3; leg++)
                {
                    int offset = 48 * i + leg * 16;
                    int partner = 48 * ((i ^ 1) % size) + leg * 16;
                    editable[offset + (focus >> (8 - 4 * leg) & 15)] = true;
                    int coordinate = rng.Next(16);
                    for (int k = 0; k < 16 && start[partner + coordinate] == 0; k++)
                        coordinate = (coordinate + 1) % 16;
                    mask[offset + coordinate] = editable[offset + coordinate] = true;
                    mask[partner + coordinate] = editable[partner + coordinate] = true;
                }
                continue;
            }
            foreach (int u in errors.Skip(1).Take(16))
                if (Match(terms[i], u) >= 2) Open(48 * i, u);
            for (int leg = 0; leg < 3; leg++)
                if (rng.Next(2) == 0) mask[i * 48 + leg * 16 + rng.Next(16)] = true;
        }
        int[] target = (int[])residual.Clone();
        int score = 0;
        for (int u = 0; u < target.Length; u++)
        {
            if (slice >= 0 && (u >> (8 - 4 * (slice / 16)) & 15) != slice % 16)
            {
                target[u] = 0;
                continue;
            }
            if (target[u] != 0) score++;
            foreach (int t in terms)
                target[u] += x[t + (u >> 8)] * x[t + 16 + (u >> 4 & 15)] * x[t + 32 + (u & 15)];
            target[u] %= p;
        }
        return new(new Template("window", p, target, start, mask, true), x, terms, slice, score, editable, focus);
    }

    private static int[]? Solve(Patch patch, int seed, Stopwatch watch, long deadline, out CpSolverStatus status, int workers = 1)
    {
        status = CpSolverStatus.Unknown;
        Template window = patch.Model;
        int p = window.P, radius = p / 2, score = patch.Score;
        var model = new CpModel();
        var vars = new IntVar[window.Start.Length];
        var changed = patch.Terms.Select(_ => new List<ILiteral>()).ToArray();
        var editable = patch.Editable;
        int Signed(int v) => v > radius ? v - p : v;
        foreach (int[] leg in window.Legs)
        {
            if (leg.Length == 0) return null;
            if (patch.Slice >= 0 && leg[0] % 48 != patch.Slice)
            {
                foreach (int i in leg)
                {
                    int fixedValue = window.Start[i];
                    vars[i] = model.NewConstant(fixedValue > radius ? fixedValue - p : fixedValue);
                }
                continue;
            }
            List<ILiteral> active = [];
            bool fixedNonzero = false;
            foreach (int i in leg)
            {
                int value = window.Start[i];
                if (editable != null && !editable[i])
                {
                    vars[i] = model.NewConstant(Signed(value));
                    fixedNonzero |= value != 0;
                    continue;
                }
                var present = model.NewBoolVar("");
                active.Add(present);
                var v = vars[i] = model.NewIntVar(-radius, radius, "");
                model.Add(v != 0).OnlyEnforceIf(present);
                model.Add(v == 0).OnlyEnforceIf(present.Not());
                model.AddHint(v, Signed(value));
                if (editable != null) changed[i / 48].Add(value == 0 ? present : present.Not());
            }
            if (!fixedNonzero && (patch.Slice < 0 || !OtherNonzero(window.Start, leg[0]))) model.AddBoolOr(active);
        }
        if (editable != null)
        {
            List<BoolVar> touched = [];
            foreach (var edits in changed)
            {
                var touch = model.NewBoolVar("");
                model.AddBoolOr(edits).OnlyEnforceIf(touch);
                touched.Add(touch);
            }
            model.Add(LinearExpr.Sum(touched) >= 2);
        }

        var rows = window.Cells();
        List<BoolVar> misses = [];
        int fixedErrors = 0;
        for (int u = 0; u < rows.Length; u++)
        {
            if (u % 64 == 0 && watch.ElapsedMilliseconds >= deadline) return null;
            var row = rows[u];
            int rhs = window.Target[u];
            if (row.Count == 0)
            {
                if (rhs != 0 && ++fixedErrors >= score) return null;
                continue;
            }

            int max = radius * radius * radius;
            List<LinearExpr> products = [];
            int constant = 0;
            foreach (var (a, b, c) in row)
            {
                if (editable != null)
                {
                    int free = (editable[a] ? 1 : 0) + (editable[b] ? 1 : 0) + (editable[c] ? 1 : 0);
                    if (free == 0)
                    {
                        constant += Signed(window.Start[a]) * Signed(window.Start[b]) * Signed(window.Start[c]);
                        continue;
                    }
                    if (free == 1)
                    {
                        int i = editable[a] ? a : editable[b] ? b : c;
                        int j = i == a ? b : a, k = i == c ? b : c;
                        products.Add(Signed(window.Start[j]) * Signed(window.Start[k]) * vars[i]);
                        continue;
                    }
                }
                var product = model.NewIntVar(-max, max, "");
                model.AddMultiplicationEquality(product, [vars[a], vars[b], vars[c]]);
                products.Add(product);
            }
            rhs = ((rhs - constant) % p + p) % p;
            if (products.Count == 0 && rhs == 0) continue;
            int bound = (products.Count * max + p - 1) / p;
            var q = model.NewIntVar(-bound, bound, "");
            var equation = model.Add(LinearExpr.Sum(products) == rhs + p * q);
            if (score > 1 || editable != null && u != patch.Focus)
            {
                var miss = model.NewBoolVar("");
                equation.OnlyEnforceIf(miss.Not());
                misses.Add(miss);
            }
        }
        if (misses.Count != 0)
        {
            var errors = LinearExpr.Sum(misses);
            model.Add(errors <= (editable != null ? 1 : score - fixedErrors - 1));
            model.Minimize(errors);
        }

        long remaining = deadline - watch.ElapsedMilliseconds;
        if (remaining <= 0) return null;
        var solver = new CpSolver
        {
            StringParameters = FormattableString.Invariant(
                $"num_search_workers:{workers} random_seed:{seed} max_time_in_seconds:{remaining / 1000.0}")
        };
        status = solver.Solve(model);
        if (status == CpSolverStatus.ModelInvalid) throw new InvalidDataException(model.Validate());
        if (status is not (CpSolverStatus.Optimal or CpSolverStatus.Feasible)) return null;
        int[] result = (int[])patch.Parent.Clone();
        foreach (int[] leg in window.Legs)
        foreach (int i in leg)
            result[patch.Terms[i / 48] + i % 48] = ((int)solver.Value(vars[i]) + p) % p;
        return result;
    }

    private static bool OtherNonzero(int[] x, int i)
    {
        int start = i / 16 * 16;
        for (int j = start; j < start + 16; j++)
            if (j != i && x[j] != 0) return true;
        return false;
    }
}
