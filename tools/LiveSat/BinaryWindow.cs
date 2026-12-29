using System.Diagnostics;
using Google.OrTools.Sat;

internal static class BinaryWindow
{
    // Only the low bits of the selected terms can change. Every coefficient
    // has a high bit, even outside the window and outside the low support.
    internal static int[]? Solve(int[] x, int[] target, int[] terms, bool[] mask, int[] certificate,
        bool coupled, int seed, Stopwatch watch, long deadline, out CpSolverStatus status, int workers = 1,
        bool[]? fixedLow = null)
    {
        status = CpSolverStatus.Unknown;
        var m = new CpModel();
        var selected = new bool[x.Length / 48];
        var low = new BoolVar?[x.Length];
        var high = coupled || certificate.Length != 0
            ? Enumerable.Range(0, x.Length).Select(_ => m.NewBoolVar("")).ToArray() : [];
        List<BoolVar> touched = [];
        foreach (int t in terms)
        {
            selected[t / 48] = true;
            List<ILiteral> changes = [];
            for (int leg = t; leg < t + 48; leg += 16)
            {
                List<ILiteral> active = [];
                for (int i = leg; i < leg + 16; i++)
                {
                    if (!mask[i] || fixedLow != null && fixedLow[i] && x[i] == 0)
                        continue;
                    var v = low[i] = m.NewBoolVar("");
                    active.Add(v);
                    if (fixedLow != null && fixedLow[i])
                        m.Add(v == 1);
                    else
                        changes.Add(x[i] == 0 ? v : v.Not());
                }
                m.AddBoolOr(active);
            }
            if (certificate.Length > 0)
            {
                var changed = m.NewBoolVar("");
                m.AddBoolOr(changes).OnlyEnforceIf(changed);
                touched.Add(changed);
            }
        }
        // Changing just one nonzero rank-one product cannot preserve its tensor over F2.
        if (touched.Count != 0)
            m.Add(LinearExpr.Sum(touched) >= 2);

        BoolVar Product(BoolVar a, BoolVar b, BoolVar c)
        {
            var v = m.NewBoolVar("");
            m.AddBoolAnd([a, b, c]).OnlyEnforceIf(v);
            m.AddBoolOr([a.Not(), b.Not(), c.Not()]).OnlyEnforceIf(v.Not());
            return v;
        }
        void Parity(List<ILiteral> bits, int rhs)
        {
            if (bits.Count == 0 && rhs == 0)
                return;
            if (rhs == 0)
                bits.Add(m.TrueLiteral());
            m.AddBoolXor(bits);
        }

        bool[] marked = new bool[target.Length];
        foreach (int u in certificate)
            marked[u] = true;
        List<ILiteral> cut = [];
        int cutRhs = 0;
        for (int u = 0; u < target.Length; u++)
        {
            if ((u & 31) == 0 && watch.ElapsedMilliseconds >= deadline)
                return null;
            int d = target[u];
            List<BoolVar> products = [];
            List<ILiteral> upper = [];
            for (int t = 0; t < x.Length; t += 48)
            {
                int a = t + (u >> 8), b = t + 16 + (u >> 4 & 15), c = t + 32 + (u & 15);
                if (!selected[t / 48])
                {
                    d -= x[a] * x[b] * x[c];
                    if (!coupled)
                        continue;
                    if ((x[b] & x[c]) != 0)
                        upper.Add(high[a]);
                    if ((x[a] & x[c]) != 0)
                        upper.Add(high[b]);
                    if ((x[a] & x[b]) != 0)
                        upper.Add(high[c]);
                    continue;
                }

                var va = low[a];
                var vb = low[b];
                var vc = low[c];
                if (va is not null && vb is not null && vc is not null)
                    products.Add(Product(va, vb, vc));
                if (!coupled && !marked[u])
                    continue;
                // (a+2A)(b+2B)(c+2C) = abc + 2(Abc+aBc+abC) mod 4.
                int first = upper.Count;
                if (vb is not null && vc is not null)
                    upper.Add(Product(high[a], vb, vc));
                if (va is not null && vc is not null)
                    upper.Add(Product(va, high[b], vc));
                if (va is not null && vb is not null)
                    upper.Add(Product(va, vb, high[c]));
                if (marked[u])
                    for (int j = first; j < upper.Count; j++)
                        cut.Add(upper[j]);
            }
            int bit = d & 1;
            if (products.Count == 0 && bit != 0)
            {
                status = CpSolverStatus.Infeasible;
                return null;
            }
            Parity([.. products], bit);
            if (!coupled && !marked[u])
                continue;
            if (products.Count >= 2)
            {
                var carry = m.NewBoolVar("");
                var q = m.NewIntVar(0, products.Count / 4, "");
                m.Add(LinearExpr.Sum(products) == bit + 2 * carry + 4 * q);
                upper.Add(carry);
                if (marked[u])
                    cut.Add(carry);
            }
            if (coupled)
                Parity(upper, (d >> 1) & 1);
            if (marked[u])
                cutRhs ^= (d >> 1) & 1;
        }
        // The certificate annihilates every frozen Jacobian column, so these
        // high bits cancel in its XOR. Keep all changed derivatives and carries.
        // Exploratory solves enforce this necessary mod-4 condition alone,
        // then submit the entire binary assignment to global elimination.
        if (certificate.Length != 0)
            Parity(cut, cutRhs);
        long remaining = deadline - watch.ElapsedMilliseconds;
        if (remaining <= 0)
            return null;
        var solver = new CpSolver
        {
            StringParameters = FormattableString.Invariant(
                $"num_search_workers:{workers} random_seed:{seed} max_time_in_seconds:{remaining / 1000.0}")
        };
        status = solver.Solve(m);
        if (status == CpSolverStatus.ModelInvalid)
            throw new InvalidDataException(m.Validate());
        if (status is not (CpSolverStatus.Optimal or CpSolverStatus.Feasible))
            return null;
        int[] y = new int[x.Length];
        for (int i = 0; i < y.Length; i++)
        {
            y[i] = low[i] is { } v ? (int)solver.Value(v) : selected[i / 48] ? 0 : x[i];
            if (coupled)
                y[i] += 2 * (int)solver.Value(high[i]);
        }
        return y;
    }
}
