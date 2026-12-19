using System.Diagnostics;
using Google.OrTools.Sat;

internal static class LiveRepair
{
    // Requests have three little-endian Int32s and one byte per coefficient.
    // Only the fixed-size coefficient vector goes to stdout.
    internal static int Serve()
    {
        using var input = new BinaryReader(Console.OpenStandardInput());
        using var output = Console.OpenStandardOutput();
        try
        {
            while (true)
            {
                int p = input.ReadInt32(), seed = input.ReadInt32(), budget = input.ReadInt32();
                byte[] bytes = new byte[47 * 48];
                input.BaseStream.ReadExactly(bytes);
                if (p is not (2 or 3 or 5) || budget <= 0 || bytes.Any(v => v >= p))
                    throw new InvalidDataException("Invalid LiveSat request");
                var x = Search(Array.ConvertAll(bytes, v => (int)v), p, seed, budget);
                output.Write(Array.ConvertAll(x, v => checked((byte)v)));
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

    internal static int[] Search(int[] original, int p, int seed, int budget)
    {
        var watch = Stopwatch.StartNew();
        var rng = new Random(seed);
        int[] current = original;
        int[] residual = Residual(current, p);
        int score = residual.Count(d => d != 0), conflict = -1;
        if (p != 2 && score > 1 && budget >= 250)
        {
            (current, score) = Basis.Change(current, score, rng, p, y => Residual(y, p).Count(d => d != 0));
            residual = Residual(current, p);
            if (Audit.Check("live", current, p) != score) throw new InvalidDataException("Invalid basis change");
        }
        int round = 0;
        while (true)
        {
            if (score == 0 && conflict == -1)
            {
                if (p != 2) break;
                if (BinaryLift.Solve(current, Target, out conflict) is { } lifted)
                {
                    if (Audit.Check("live", lifted, 4) != 0) throw new InvalidDataException("Invalid mod-4 lift");
                    return lifted;
                }
            }
            if (watch.ElapsedMilliseconds + 15 >= budget) break;
            var errors = Enumerable.Range(0, 4096).Where(u => residual[u] != 0).ToArray();
            rng.Shuffle(errors);
            int focus = errors.Length == 0 ? conflict : errors[0];
            int size = rng.Next(8, 13);
            // For noisy odd-field starts, spend up to a fifth of the budget on
            // linear slices. Each varies one coordinate in all selected products.
            int slice = -1;
            if (p != 2 && score > 1 && watch.ElapsedMilliseconds < budget / 5)
            {
                int axis = rng.Next(3);
                slice = axis * 16 + (focus >> (8 - axis * 4) & 15);
            }
            var patch = Window(current, residual, p, focus, errors, size, rng, slice);
            // Charge model construction to this request. Reserve time for another
            // support if the first window consumes its entire solver allowance.
            long deadline = slice >= 0 ? budget / 5 : round++ == 0 ? budget * 3L / 5 : budget;
            var candidate = Solve(patch, rng.Next(), watch, deadline);
            if (candidate == null) continue;
            var next = Residual(candidate, p);
            int count = next.Count(d => d != 0);
            if ((p == 2 ? count != 0 : count >= score) || Audit.Check("live", candidate, p) != count)
                throw new InvalidDataException("Invalid CP-SAT assignment");
            current = candidate;
            residual = next;
            score = count;
            conflict = -1;
        }
        return p == 2 ? original : current;
    }

    private sealed record Patch(Template Model, int[] Parent, int[] Terms, int Slice, int Score);

    private static Patch Window(int[] x, int[] residual, int p, int focus, int[] errors, int size, Random rng, int slice)
    {
        int[] order = Enumerable.Range(0, 47).Select(t => t * 48).ToArray();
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
        return new(new Template("window", p, target, start, mask, true), x, terms, slice, score);
    }

    private static int[]? Solve(Patch patch, int seed, Stopwatch watch, long deadline)
    {
        Template window = patch.Model;
        int p = window.P, radius = p / 2, score = patch.Score;
        var model = new CpModel();
        var vars = new IntVar[window.Start.Length];
        List<ILiteral> changes = [];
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
            foreach (int i in leg)
            {
                var present = model.NewBoolVar("");
                active.Add(present);
                int value = window.Start[i];
                if (p == 2)
                {
                    vars[i] = present;
                    changes.Add(value == 0 ? present : present.Not());
                }
                else
                {
                    var v = vars[i] = model.NewIntVar(-radius, radius, "");
                    model.Add(v != 0).OnlyEnforceIf(present);
                    model.Add(v == 0).OnlyEnforceIf(present.Not());
                    model.AddHint(v, value > radius ? value - p : value);
                }
            }
            if (patch.Slice < 0 || !OtherNonzero(window.Start, leg[0])) model.AddBoolOr(active);
        }
        if (p == 2 && score == 0) model.AddBoolOr(changes);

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
                if (rhs != 0 && (++fixedErrors >= score || p == 2)) return null;
                continue;
            }
            if (p == 2)
            {
                List<ILiteral> parity = [];
                foreach (var (a, b, c) in row)
                {
                    ILiteral[] factors = [(BoolVar)vars[a], (BoolVar)vars[b], (BoolVar)vars[c]];
                    var product = model.NewBoolVar("");
                    model.AddBoolAnd(factors).OnlyEnforceIf(product);
                    model.AddBoolOr(factors.Select(v => v.Not())).OnlyEnforceIf(product.Not());
                    parity.Add(product);
                }
                if (rhs == 0) parity.Add(model.TrueLiteral());
                model.AddBoolXor(parity);
                continue;
            }

            int max = radius * radius * radius;
            List<LinearExpr> products = [];
            foreach (var (a, b, c) in row)
            {
                var product = model.NewIntVar(-max, max, "");
                model.AddMultiplicationEquality(product, [vars[a], vars[b], vars[c]]);
                products.Add(product);
            }
            int bound = (row.Count * max + p - 1) / p;
            var q = model.NewIntVar(-bound, bound, "");
            var equation = model.Add(LinearExpr.Sum(products) == rhs + p * q);
            if (score > 1)
            {
                var miss = model.NewBoolVar("");
                equation.OnlyEnforceIf(miss.Not());
                misses.Add(miss);
            }
        }
        if (misses.Count != 0)
        {
            var errors = LinearExpr.Sum(misses);
            model.Add(errors <= score - fixedErrors - 1);
            model.Minimize(errors);
        }

        long remaining = deadline - watch.ElapsedMilliseconds;
        if (remaining <= 0) return null;
        var solver = new CpSolver
        {
            StringParameters = FormattableString.Invariant(
                $"num_search_workers:1 random_seed:{seed} max_time_in_seconds:{remaining / 1000.0}")
        };
        var status = solver.Solve(model);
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
