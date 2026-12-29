using System.Diagnostics;
using System.Globalization;
using Google.OrTools.Sat;
using Microsoft.Z3;

record Answer(string Status, int[]? Values, double Build, double Solve, long Sweeps = 0, int Attempts = 0, int Solved = 0);

static class Solvers
{
    public static Answer Cp(Template t, int budget)
    {
        var watch = Stopwatch.StartNew();
        var m = new CpModel();
        var x = new IntVar[t.Mask.Length];
        foreach (var leg in t.Legs)
        {
            List<ILiteral> active = [];
            foreach (int i in leg)
            {
                if (t.P == 2)
                {
                    var v = m.NewBoolVar("");
                    x[i] = v;
                    active.Add(v);
                }
                else if (t.Optional)
                {
                    var present = m.NewBoolVar("");
                    x[i] = m.NewIntVar(-1, 1, "");
                    m.AddAbsEquality(present, x[i]);
                    active.Add(present);
                }
                else
                {
                    x[i] = m.NewIntVarFromDomain(Google.OrTools.Util.Domain.FromValues([-1, 1]), "");
                }
            }
            if (active.Count > 0)
                m.AddBoolOr(active);
            if (!t.Optional && leg[0] / 16 % 3 < 2)
                m.Add(x[leg[0]] == 1);
        }
        var rows = t.Cells();
        for (int u = 0; u < rows.Length; u++)
        {
            var row = rows[u];
            if (row.Count == 0 && t.Target[u] == 0)
                continue;
            if (t.P == 2)
            {
                var products = new List<ILiteral>();
                foreach (var (a, b, c) in row)
                {
                    BoolVar v = m.NewBoolVar("");
                    ILiteral[] abc = [(BoolVar)x[a], (BoolVar)x[b], (BoolVar)x[c]];
                    m.AddBoolAnd(abc).OnlyEnforceIf(v);
                    m.AddBoolOr(abc.Select(i => i.Not())).OnlyEnforceIf(v.Not());
                    products.Add(v);
                }
                if (t.Target[u] == 0)
                    products.Add(m.TrueLiteral());
                m.AddBoolXor(products);
            }
            else
            {
                List<LinearExpr> products = [];
                foreach (var (a, b, c) in row)
                {
                    var v = m.NewIntVar(-1, 1, "");
                    m.AddMultiplicationEquality(v, new LinearExpr[] { x[a], x[b], x[c] });
                    products.Add(v);
                }
                var sum = LinearExpr.Sum(products);
                if (t.P == 0)
                    m.Add(sum == t.Target[u]);
                else
                    m.Add(sum == t.Target[u] + t.P * m.NewIntVar(-row.Count, row.Count, ""));
            }
        }
        var solver = new CpSolver
        {
            StringParameters = "num_search_workers:1 random_seed:7 max_time_in_seconds:" +
                (budget / 1000.0).ToString(CultureInfo.InvariantCulture)
        };
        double build = watch.Elapsed.TotalMilliseconds;
        watch.Restart();
        var status = solver.Solve(m);
        double ms = watch.Elapsed.TotalMilliseconds;
        if (status == CpSolverStatus.ModelInvalid)
            throw new InvalidDataException(m.Validate());
        if (status == CpSolverStatus.Infeasible)
            return new("UNSAT", null, build, ms);
        if (status == CpSolverStatus.Unknown)
            return new("UNKNOWN", null, build, ms);
        return new("SAT", x.Select(v => v == null ? 0 : (int)solver.Value(v)).ToArray(), build, ms);
    }

    // Count shifted products 1 + abc (0, 1 or 2) using only Boolean gates.
    // Use a separate 3-state automaton for ternary residues.
    static BoolExpr BooleanSum(Context z, (BoolExpr Active, BoolExpr Neg)[] products, int rhs, int p)
    {
        if (p == 2)
            return products.Aggregate(z.MkBool(rhs == 0), (a, v) => z.MkXor(a, v.Active));
        if (p == 3)
        {
            BoolExpr[] state = [z.MkTrue(), z.MkFalse(), z.MkFalse()];
            foreach (var (on, neg) in products)
            {
                // Add -1 or +1 modulo three, keeping the state for absent products.
                state = Enumerable.Range(0, 3).Select(j =>
                {
                    var next = (BoolExpr)z.MkITE(neg, state[(j + 1) % 3], state[(j + 2) % 3]);
                    return on.IsTrue ? next : (BoolExpr)z.MkITE(on, next, state[j]);
                }).ToArray();
            }
            return state[(rhs + 3) % 3];
        }
        var bits = new List<BoolExpr>();
        foreach (var (active, neg) in products)
        {
            BoolExpr carry = z.MkFalse();
            int n = Math.Max(2, bits.Count);
            for (int i = 0; i < n; i++)
            {
                var b = i == 0 ? z.MkNot(active) : i == 1 ? z.MkAnd(active, z.MkNot(neg)) : z.MkFalse();
                var a = i < bits.Count ? bits[i] : z.MkFalse();
                var ab = z.MkXor(a, b);
                var s = z.MkXor(ab, carry);
                carry = z.MkOr(z.MkAnd(a, b), z.MkAnd(ab, carry));
                if (i == bits.Count)
                    bits.Add(s);
                else
                    bits[i] = s;
            }
            // Add a high bit only when the partial sum can reach it.
            if ((1 << n) <= 2 * products.Length)
                bits.Add(carry);
        }
        int target = products.Length + rhs;
        if (target < 0 || target > 2 * products.Length)
            return z.MkFalse();
        return z.MkAnd(bits.Select((v, i) => (target >> i & 1) == 1 ? v : z.MkNot(v)));
    }

    static BoolExpr BvSum(Context z, (BoolExpr Active, BoolExpr Neg)[] products, int rhs, int p)
    {
        // A maximum of 47 shifted products contributes at most 94.
        BitVecExpr Num(int n) => z.MkBV(n, 7);
        BitVecExpr sum = Num(0);
        foreach (var (on, neg) in products)
        {
            var value = p == 2 ? z.MkITE(on, Num(1), Num(0)) :
                z.MkITE(on, z.MkITE(neg, Num(0), Num(2)), Num(1));
            sum = z.MkBVAdd(sum, (BitVecExpr)value);
        }
        int target = p == 2 ? rhs : products.Length + rhs;
        return p == 0 ? z.MkEq(sum, Num(target)) :
            z.MkEq(z.MkBVURem(sum, Num(p)), Num((target % p + p) % p));
    }

    public static Answer Z3(Template t, int budget, string mode)
    {
        var watch = Stopwatch.StartNew();
        using var z = new Context();
        var on = new BoolExpr[t.Mask.Length];
        var neg = new BoolExpr[t.Mask.Length];
        List<BoolExpr> hard = [], goals = [];
        foreach (var leg in t.Legs)
        {
            foreach (int i in leg)
            {
                on[i] = t.Optional ? z.MkBoolConst(z.MkSymbol(2 * i)) : z.MkTrue();
                neg[i] = t.P == 2 || (!t.Optional && leg[0] == i && i / 16 % 3 < 2)
                    ? z.MkFalse() : z.MkBoolConst(z.MkSymbol(2 * i + 1));
                if (t.Optional && t.P != 2)
                    hard.Add(z.MkImplies(neg[i], on[i]));
            }
            if (t.Optional)
                hard.Add(z.MkOr(leg.Select(i => on[i])));
        }
        var rows = t.Cells();
        for (int i = 0; i < rows.Length; ++i)
        {
            if (rows[i].Count == 0 && t.Target[i] == 0)
                continue;
            var products = rows[i].Select(q =>
                (t.Optional ? z.MkAnd(on[q.A], on[q.B], on[q.C]) : z.MkTrue(),
                 t.P == 2 ? z.MkFalse() : z.MkXor(z.MkXor(neg[q.A], neg[q.B]), neg[q.C]))).ToArray();
            goals.Add(mode == "smt" ? BvSum(z, products, t.Target[i], t.P)
                : BooleanSum(z, products, t.Target[i], t.P));
        }
        using var param = z.MkParams();
        param.Add("timeout", (uint)budget);
        Status result;
        Model? model = null;
        double build;
        if (mode == "maxsat")
        {
            using var opt = z.MkOptimize();
            opt.Parameters = param;
            opt.Assert(hard.ToArray());
            foreach (var g in goals)
                opt.AssertSoft(g, 1, "cells");
            build = watch.Elapsed.TotalMilliseconds;
            watch.Restart();
            result = opt.Check();
            if (result == Status.SATISFIABLE)
                model = opt.Model;
        }
        else
        {
            using var solver = mode == "sat" ? z.MkSolver(z.MkTactic("sat")) : z.MkSolver("QF_BV");
            solver.Parameters = param;
            solver.Assert(hard.ToArray());
            solver.Assert(goals.ToArray());
            build = watch.Elapsed.TotalMilliseconds;
            watch.Restart();
            result = solver.Check();
            if (result == Status.SATISFIABLE)
                model = solver.Model;
        }
        double ms = watch.Elapsed.TotalMilliseconds;
        if (model == null)
            return new(result == Status.UNSATISFIABLE ? "UNSAT" : "UNKNOWN", null, build, ms);
        bool Read(BoolExpr e) => model.Evaluate(e, true).IsTrue;
        var x = new int[t.Mask.Length];
        foreach (var leg in t.Legs)
            foreach (int i in leg)
                x[i] = !Read(on[i]) ? 0 : Read(neg[i]) ? -1 : 1;
        model.Dispose();
        return new(mode == "maxsat" ? "OPT" : "SAT", x, build, ms);
    }
}

