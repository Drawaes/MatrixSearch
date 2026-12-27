using System.Diagnostics;
using Google.OrTools.Sat;

// An equation is u_owner(i)^T C_ij v_owner(j) = [i=j] (mod p).
// Free both four-vectors of each orbit touched by a violated equation.
// Every incident cell, including previously satisfied cells, is constrained.
internal static class LoopRepair
{
    internal static byte[] Solve(BinaryReader input, int p, int seed, int budget)
    {
        int n = input.ReadInt32();
        if (n is < 1 or > 64 || budget <= 0) throw new InvalidDataException("Invalid loop frame");
        byte[] owners = new byte[64], c = new byte[4096 * 16], initial = new byte[8 * n];
        input.BaseStream.ReadExactly(owners);
        input.BaseStream.ReadExactly(c);
        input.BaseStream.ReadExactly(initial);
        if (owners.Any(x => x >= n) || c.Any(x => x >= p) || initial.Any(x => x >= p))
            throw new InvalidDataException("Invalid loop coefficients");
        var clock = Stopwatch.StartNew();
        var active = new bool[n];
        for (int h = 0; h < 4096; h++)
        {
            int a = owners[h / 64], b = owners[h % 64], value = 0;
            for (int k = 0; k < 16; k++)
                value += c[16 * h + k] * initial[8 * a + k / 4] * initial[8 * b + 4 + k % 4];
            if (value % p != (h % 65 == 0 ? 1 : 0)) active[a] = active[b] = true;
        }
        if (!active.Contains(true)) return initial;
        var model = new CpModel();
        int radius = p / 2;
        int Signed(int x) => x > radius ? x - p : x;
        var vars = new IntVar[initial.Length];
        for (int i = 0; i < vars.Length; i++)
        {
            int val = Signed(initial[i]);
            vars[i] = active[i / 8] ? model.NewIntVar(-radius, radius, "") : model.NewConstant(val);
            if (active[i / 8]) model.AddHint(vars[i], val);
        }

        var products = new Dictionary<(int, int), IntVar>();
        var seen = new HashSet<(int, int, int, string)>();
        for (int h = 0; h < 4096; h++)
        {
            if ((h & 63) == 0 && clock.ElapsedMilliseconds >= budget) return initial;
            int a = owners[h / 64], b = owners[h % 64], target = h % 65 == 0 ? 1 : 0;
            if (!active[a] && !active[b]) continue;
            if (!seen.Add((a, b, target, Convert.ToHexString(c.AsSpan(16 * h, 16))))) continue;
            var terms = new List<LinearExpr>();
            for (int k = 0; k < 16; k++)
            {
                int scale = Signed(c[h * 16 + k]);
                if (scale == 0) continue;
                int i = 8 * a + k / 4, j = 8 * b + 4 + k % 4;
                if (!active[a]) terms.Add(scale * Signed(initial[i]) * vars[j]);
                else if (!active[b]) terms.Add(scale * Signed(initial[j]) * vars[i]);
                else
                {
                    if (!products.TryGetValue((i, j), out var product))
                    {
                        product = model.NewIntVar(-radius * radius, radius * radius, "");
                        model.AddMultiplicationEquality(product, [vars[i], vars[j]]);
                        products[(i, j)] = product;
                    }
                    terms.Add(scale * product);
                }
            }
            if (terms.Count == 0)
            {
                if (target != 0) return initial;
                continue;
            }
            int bound = (terms.Count * radius * radius * radius + p) / p;
            model.Add(LinearExpr.Sum(terms) == target + p * model.NewIntVar(-bound, bound, ""));
        }
        long remaining = budget - clock.ElapsedMilliseconds;
        if (remaining <= 0) return initial;
        var solver = new CpSolver
        {
            StringParameters = FormattableString.Invariant(
                $"num_search_workers:2 random_seed:{seed} max_time_in_seconds:{remaining / 1000.0}")
        };
        var status = solver.Solve(model);
        if (status == CpSolverStatus.ModelInvalid) throw new InvalidDataException(model.Validate());
        return status is CpSolverStatus.Optimal or CpSolverStatus.Feasible
            ? Array.ConvertAll(vars, v => (byte)((solver.Value(v) + p) % p)) : initial;
    }
}
