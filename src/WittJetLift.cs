using System.Numerics;

internal static partial class RankGpu
{
    private static readonly int[] SmallLiftDenominators = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];

    // Three-leg projective WeightedSamples normalization modulo p:
    // normalizes each leg independently to maximize {-1, 0, 1} entries (tie-broken by minimal balanced L1 height)
    // and folds the reciprocal scalar product weight (s0 * s1 * s2)^{-1} mod p onto the sparsest leg.
    internal static int[] NormalizeWeightedSamplesModP(ReadOnlySpan<int> x, int p)
    {
        int rank = x.Length / Width;
        int[] y = new int[x.Length];
        Span<int> bestSa = stackalloc int[3];
        Span<int> legNnz = stackalloc int[3];

        for (int t = 0; t < rank; t++)
        {
            int baseT = Width * t;
            int prodS = 1;
            for (int a = 0; a < 3; a++)
            {
                int off = baseT + 16 * a;
                int bestS = 1, bestSmall = -1, bestH = int.MaxValue, bestLead = 0, nnz = 0;
                for (int c = 0; c < 16; c++)
                    if (Mod(x[off + c], p) != 0)
                        nnz++;
                legNnz[a] = nnz;
                if (nnz == 0)
                    continue;

                for (int s = 1; s < p; s++)
                {
                    int small = 0, h = 0, lead = 0;
                    for (int c = 0; c < 16; c++)
                    {
                        int v = Mod(x[off + c], p) * s % p;
                        if (lead == 0 && v != 0)
                            lead = v <= p / 2 ? 2 : 1;
                        int bv = Math.Min(v, p - v);
                        h += bv;
                        if (bv <= 1)
                            small++;
                    }
                    if (small > bestSmall ||
                        (small == bestSmall && (h < bestH || (h == bestH && lead > bestLead))))
                    {
                        bestSmall = small;
                        bestH = h;
                        bestLead = lead;
                        bestS = s;
                    }
                }
                bestSa[a] = bestS;
                prodS = prodS * bestS % p;
            }

            int carry = legNnz[0] <= legNnz[1] && legNnz[0] <= legNnz[2]
                ? 0
                : (legNnz[1] <= legNnz[2] ? 1 : 2);
            int gamma = Reciprocal(prodS, p);
            for (int a = 0; a < 3; a++)
            {
                int mul = a == carry ? bestSa[a] * gamma % p : bestSa[a];
                for (int c = 0; c < 16; c++)
                    y[baseT + 16 * a + c] = Mod(x[baseT + 16 * a + c], p) * mul % p;
            }
        }
        return y;
    }

    // Projective WeightedSamples rational reconstruction modulo p^k:
    // normalizes each leg via unit-pivot integer multipliers {1, 2, 3, 4, 6, 8} coprime to p
    // and reconstructs the single scalar product weight gamma_t = (s0 * s1 * s2)^{-1} == num / den (mod m)
    // before verifying exactness across all 4,096 tensor coordinates.
    internal static int[]? WeightedSamplesRationalResidues(BigInteger[] x, int p, BigInteger m)
    {
        if (x.Length == 0 || x.Length % Width != 0)
            return null;
        int rank = x.Length / Width;
        int[] y = new int[x.Length];
        ReadOnlySpan<int> mults = [1, 2, 3, 4, 6, 8];
        int[][] legs = [new int[16], new int[16], new int[16]];
        Span<int> peak = stackalloc int[3];

        for (int t = 0; t < rank; t++)
        {
            int baseT = Width * t;
            BigInteger prodScale = 1;
            for (int a = 0; a < 3; a++)
            {
                int bestC = -1;
                long bestScore = long.MaxValue;
                BigInteger bestS = 1;
                for (int c = 0; c < 16; c++)
                {
                    BigInteger val = Canon(x[baseT + 16 * a + c], m);
                    if (val % p == 0)
                        continue;
                    BigInteger inv = UnitInverse(val, m, p);
                    for (int mi = 0; mi < mults.Length; mi++)
                    {
                        int mult = mults[mi];
                        if (mult % p == 0)
                            continue;
                        BigInteger s = Canon(inv * mult, m);
                        long score = 0;
                        bool ok = true;
                        for (int j = 0; j < 16; j++)
                        {
                            BigInteger v = Canon(x[baseT + 16 * a + j] * s, m);
                            if (2 * v > m)
                                v -= m;
                            if (BigInteger.Abs(v) > 64)
                            {
                                ok = false;
                                break;
                            }
                            score += (long)BigInteger.Abs(v);
                        }
                        if (ok && score < bestScore)
                        {
                            bestScore = score;
                            bestC = c;
                            bestS = s;
                        }
                    }
                }
                if (bestC < 0)
                    return null;
                int maxAbs = 0;
                for (int j = 0; j < 16; j++)
                {
                    BigInteger v = Canon(x[baseT + 16 * a + j] * bestS, m);
                    if (2 * v > m)
                        v -= m;
                    int iv = (int)v;
                    legs[a][j] = iv;
                    int av = Math.Abs(iv);
                    if (av > maxAbs)
                        maxAbs = av;
                }
                peak[a] = maxAbs;
                prodScale = Canon(prodScale * bestS, m);
            }

            BigInteger invP = UnitInverse(prodScale, m, p);
            int bestNum = 0, bestDen = 1, bestCost = int.MaxValue;
            for (int di = 0; di < SmallLiftDenominators.Length; di++)
            {
                int den = SmallLiftDenominators[di];
                if (den % p == 0 || Scale % den != 0)
                    continue;
                BigInteger num = Canon(invP * den, m);
                if (2 * num > m)
                    num -= m;
                if (num.IsZero || BigInteger.Abs(num) > 64 * den)
                    continue;
                int cost = 2 * (int)BigInteger.Abs(num) + den;
                if (cost < bestCost)
                {
                    bestCost = cost;
                    bestNum = (int)num;
                    bestDen = den;
                }
            }
            if (bestCost == int.MaxValue)
                return null;

            int carry = peak[0] <= peak[1] && peak[0] <= peak[2] ? 0 : (peak[1] <= peak[2] ? 1 : 2);
            for (int a = 0; a < 3; a++)
            {
                long factor = a == carry ? (long)bestNum * (Scale / bestDen) : Scale;
                for (int c = 0; c < 16; c++)
                {
                    long val = factor * legs[a][c];
                    if (Math.Abs(val) > int.MaxValue / 2)
                        return null;
                    y[baseT + 16 * a + c] = (int)val;
                }
            }
        }
        return HasProducts(y) && Exact(y) ? y : null;
    }

    // Predicts the next p-adic digit of each coordinate from its minimal-complexity rational approximation b / d == x[i] (mod m)
    // right from depth >= 1 (using explicit small denominators when sqrt(m) is too small for continued fractions),
    // preventing free=0 Hensel steps from pushing positive-dimensional or Kuranishi-obstructed points off smooth gauge orbits.
    private static BigInteger[] PredictNextRationalDigits(BigInteger[] x, int p, BigInteger m, BigInteger mp)
    {
        BigInteger[] res = new BigInteger[x.Length];
        var cache = new Dictionary<BigInteger, BigInteger>();
        for (int i = 0; i < x.Length; i++)
        {
            BigInteger val = Canon(x[i], m);
            if (val.IsZero)
            {
                res[i] = BigInteger.Zero;
                continue;
            }
            if (!cache.TryGetValue(val, out var guess))
            {
                if (m <= 169)
                {
                    long mi = (long)m, vm = (long)val;
                    long bestB = vm, bestD = 1, bestCost = long.MaxValue;
                    for (int di = 0; di < SmallLiftDenominators.Length; di++)
                    {
                        int d = SmallLiftDenominators[di];
                        if (d > 16 || d % p == 0)
                            continue;
                        long b = vm * d % mi;
                        if (2 * b > mi)
                            b -= mi;
                        long cost = 2 * Math.Abs(b) + d;
                        if (cost < bestCost)
                        {
                            bestCost = cost;
                            bestB = b;
                            bestD = d;
                        }
                    }
                    guess = Canon(bestB * UnitInverse(bestD, mp, p), mp);
                }
                else
                {
                    BigInteger a = m, b = val, u = 0, v = 1;
                    while (2 * b * b > m)
                    {
                        var t = a / b;
                        (a, b) = (b, a - t * b);
                        (u, v) = (v, u - t * v);
                    }
                    guess = val;
                    if (v % p != 0 && BigInteger.Abs(v) <= 65536 && BigInteger.Abs(b) <= 65536)
                    {
                        var next = Canon(b * UnitInverse(v, mp, p), mp);
                        if (next % m == val)
                            guess = next;
                    }
                }
                cache[val] = guess;
            }
            res[i] = guess;
        }
        return res;
    }

    private static int[] ComputeScaledResidualModP(BigInteger[] x, BigInteger m, int p)
    {
        BigInteger mp = m * p;
        var err = Array.ConvertAll(Formulas.Target(4), z => (BigInteger)z);
        for (int t = 0; t < x.Length; t += Width)
            for (int i = 0; i < 16; i++)
                if (!x[t + i].IsZero)
                    for (int j = 0; j < 16; j++)
                        if (!x[t + 16 + j].IsZero)
                        {
                            var z = x[t + i] * x[t + 16 + j] % mp;
                            for (int k = 0; k < 16; k++)
                                if (!x[t + 32 + k].IsZero)
                                    err[256 * i + 16 * j + k] -= z * x[t + 32 + k];
                        }
        int[] rhs = new int[4096];
        for (int u = 0; u < 4096; u++)
            rhs[u] = (int)Canon(Canon(err[u], mp) / m, p);
        return rhs;
    }

    private static int[][] ComputeModPJacobianKernel(int[] x0, int p, int onlyAxis = -1)
    {
        int cols = x0.Length;
        var pivRows = new (int[] Cols, int[] Vals)?[cols];
        int[] row = new int[cols];
        for (int coord = 0; coord < 4096; coord++)
        {
            Array.Clear(row);
            int ci = coord >> 8, cj = (coord >> 4) & 15, ck = coord & 15;
            for (int off = 0; off < cols; off += Width)
            {
                int a = off + ci, b = off + 16 + cj, c = off + 32 + ck;
                if (onlyAxis < 0 || onlyAxis == 0)
                    row[a] = (row[a] + x0[b] * x0[c]) % p;
                if (onlyAxis < 0 || onlyAxis == 1)
                    row[b] = (row[b] + x0[a] * x0[c]) % p;
                if (onlyAxis < 0 || onlyAxis == 2)
                    row[c] = (row[c] + x0[a] * x0[b]) % p;
            }
            for (int col = 0; col < cols; col++)
            {
                int val = row[col];
                if (val == 0)
                    continue;
                if (pivRows[col] is { } ex)
                {
                    for (int i = 0; i < ex.Cols.Length; i++)
                        row[ex.Cols[i]] = Mod(row[ex.Cols[i]] - val * ex.Vals[i], p);
                    row[col] = 0;
                    continue;
                }
                int inv = Reciprocal(val, p);
                List<int> cL = [], vL = [];
                for (int j = col + 1; j < cols; j++)
                    if (row[j] != 0)
                    {
                        cL.Add(j);
                        vL.Add(row[j] * inv % p);
                    }
                pivRows[col] = (cL.ToArray(), vL.ToArray());
                break;
            }
        }

        int[] freeCols = Enumerable.Range(0, cols)
            .Where(c => (onlyAxis < 0 || c % Width / 16 == onlyAxis) && pivRows[c] == null)
            .ToArray();
        int[][] kerBasis = new int[freeCols.Length][];
        for (int fi = 0; fi < freeCols.Length; fi++)
        {
            int[] kv = new int[cols];
            kv[freeCols[fi]] = 1;
            for (int col = cols - 1; col >= 0; col--)
            {
                if (pivRows[col] is not { } pr)
                    continue;
                int s = 0;
                for (int i = 0; i < pr.Cols.Length; i++)
                    s += kv[pr.Cols[i]] * pr.Vals[i];
                kv[col] = Mod(-s, p);
            }
            kerBasis[fi] = kv;
        }
        return kerBasis;
    }

    // Multi-scale Witt-jet carry kernel repair:
    // Whenever xNext (exact mod mp = p^{k+1}) hits a cokernel obstruction at mod mp*p = p^{k+2},
    // solves the transposed Witt-vector carry system ((J_Z(x) * kappa) / divFactor)^T w_q == w_q^T C_{k+1} (mod p)
    // over kappa in ker_{F_p} J(x0) across step scales stepM in {m, m / p} (and Q == 0 single-axis kernels when m == p).
    internal static BigInteger[]? RepairWithWittJetCarry(BigInteger[] xNext, int[] x0, int p, BigInteger m, BigInteger mp)
    {
        int cols = x0.Length;
        int[][] fullKer = ComputeModPJacobianKernel(x0, p, -1);
        if (fullKer.Length == 0)
            return null;

        List<(BigInteger StepM, int[][] Basis)> plans = [(m, fullKer)];
        if (m == p)
        {
            for (int ax = 0; ax < 3; ax++)
            {
                var axKer = ComputeModPJacobianKernel(x0, p, ax);
                if (axKer.Length > 0)
                    plans.Add((m, axKer));
            }
        }
        else if (m >= (BigInteger)p * p)
        {
            plans.Add((m / p, fullKer));
        }

        BigInteger mp2 = mp * p;
        for (int pi = 0; pi < plans.Count; pi++)
        {
            var (stepM, kerBasis) = plans[pi];
            BigInteger divFactor = mp / stepM;
            BigInteger modJ = divFactor * p;
            BigInteger[] xWork = xNext.ToArray();
            var witnesses = new List<(int Cell, int Weight)[]>();

            for (int iter = 0; iter < 3; iter++)
            {
                int[] rhsRem = ComputeScaledResidualModP(xWork, mp, p);
                if (LiftCorrections(x0, p, 1, false, rhsRem) != null)
                    return xWork;

                var mw = LiveState.GetMultiWitnessObstructionBasis(x0, p, maxWitnesses: 128, rhsRem);
                foreach (var w in mw.Witnesses)
                    witnesses.Add(w);
                if (witnesses.Count == 0)
                    break;

                int nw = witnesses.Count, dKer = kerBasis.Length;
                int[][] mat = new int[nw][];
                bool scaleValid = true;
                for (int q = 0; q < nw; q++)
                {
                    mat[q] = new int[dKer + 1];
                    var wq = witnesses[q];
                    BigInteger[] gq = new BigInteger[cols];
                    long bq = 0;
                    foreach (var (cell, weight) in wq)
                    {
                        int w = Mod(weight, p);
                        if (w == 0)
                            continue;
                        bq = (bq + (long)w * rhsRem[cell]) % p;
                        int ci = cell >> 8, cj = (cell >> 4) & 15, ck = cell & 15;
                        for (int off = 0; off < cols; off += Width)
                        {
                            BigInteger xa = xWork[off + ci] % modJ;
                            BigInteger xb = xWork[off + 16 + cj] % modJ;
                            BigInteger xc = xWork[off + 32 + ck] % modJ;
                            gq[off + ci] += w * xb * xc;
                            gq[off + 16 + cj] += w * xa * xc;
                            gq[off + 32 + ck] += w * xa * xb;
                        }
                    }
                    for (int r = 0; r < dKer; r++)
                    {
                        BigInteger dot = 0;
                        var kr = kerBasis[r];
                        for (int i = 0; i < cols; i++)
                            if (kr[i] != 0)
                                dot += gq[i] * kr[i];
                        if (dot % divFactor != 0)
                        {
                            scaleValid = false;
                            break;
                        }
                        mat[q][r] = (int)Canon(dot / divFactor, p);
                    }
                    if (!scaleValid)
                        break;
                    mat[q][dKer] = (int)Mod(bq, p);
                }
                if (!scaleValid)
                    break;

                int pivRow = 0;
                int[] pivCol = Enumerable.Repeat(-1, nw).ToArray();
                for (int col = 0; col < dKer && pivRow < nw; col++)
                {
                    int sel = -1;
                    for (int r = pivRow; r < nw; r++)
                        if (mat[r][col] != 0)
                        {
                            sel = r;
                            break;
                        }
                    if (sel < 0)
                        continue;
                    (mat[pivRow], mat[sel]) = (mat[sel], mat[pivRow]);
                    int inv = Reciprocal(mat[pivRow][col], p);
                    for (int c = col; c <= dKer; c++)
                        mat[pivRow][c] = mat[pivRow][c] * inv % p;
                    for (int r = 0; r < nw; r++)
                    {
                        if (r == pivRow || mat[r][col] == 0)
                            continue;
                        int f = mat[r][col];
                        for (int c = col; c <= dKer; c++)
                            mat[r][c] = Mod(mat[r][c] - f * mat[pivRow][c], p);
                    }
                    pivCol[pivRow++] = col;
                }
                if (pivRow == 0)
                    break;

                BigInteger[] cand = xWork.ToArray();
                for (int r = 0; r < pivRow; r++)
                {
                    int ar = mat[r][dKer];
                    if (ar == 0)
                        continue;
                    var kr = kerBasis[pivCol[r]];
                    for (int i = 0; i < cols; i++)
                        if (kr[i] != 0)
                            cand[i] = Canon(cand[i] + stepM * (ar * kr[i] % p), mp2);
                }
                if (stepM < m)
                {
                    int[] rhsTop = ComputeScaledResidualModP(cand, m, p);
                    var corrTop = LiftCorrections(x0, p, 1, false, rhsTop);
                    if (corrTop == null)
                        break;
                    for (int i = 0; i < cols; i++)
                        cand[i] = Canon(cand[i] + m * corrTop[0][i], mp);
                }
                else
                {
                    for (int i = 0; i < cols; i++)
                        cand[i] = Canon(cand[i], mp);
                }
                xWork = cand;
            }

            int[] rhsFinal = ComputeScaledResidualModP(xWork, mp, p);
            if (LiftCorrections(x0, p, 1, false, rhsFinal) != null)
                return xWork;
        }
        return null;
    }

    private static int[]? TryWittJetAndWeightedSamplesLift(
        int[] residues, int p, ref int power, ConstraintPool? pool, bool fromMod4, Action<string>? publish)
    {
        int initial = fromMod4 ? 4 : p;
        var initBig = Array.ConvertAll(residues, v => (BigInteger)Mod(v, initial));
        if (WeightedSamplesRationalResidues(initBig, p, initial) is { } direct)
            return direct;

        var starts = new List<int[]>();
        if (!fromMod4)
        {
            int[] ws0 = NormalizeWeightedSamplesModP(residues, p);
            starts.Add(ws0);
            try
            {
                var pf = PrimeFrame(Array.ConvertAll(ws0, v => (BigInteger)v), p, p);
                int[] pfMod = NormalizeWeightedSamplesModP(Array.ConvertAll(pf, v => (int)Canon(v, p)), p);
                if (!pfMod.SequenceEqual(ws0))
                    starts.Add(pfMod);
            }
            catch (InvalidDataException) { /* Non-line start; keep ws0. */ }
        }
        int[] rawMod = Array.ConvertAll(residues, v => Mod(v, initial));
        if (starts.Count == 0 || !starts[0].SequenceEqual(rawMod))
            starts.Add(rawMod);

        int startDepth = fromMod4 ? 2 : 1;
        for (int si = 0; si < starts.Count; si++)
        {
            var start = starts[si];
            BigInteger m = initial;
            BigInteger[] x = Array.ConvertAll(start, v => (BigInteger)v);
            int[] baseField = Array.ConvertAll(start, v => Mod(v, p));

            for (int depth = startDepth; depth <= 16; depth++)
            {
                power = Math.Max(power, depth);
                if (pool != null)
                    pool.LiftNodes++;

                if (WeightedSamplesRationalResidues(x, p, m) is { } wsHit)
                    return wsHit;
                if (depth >= 4 && depth % 4 == 0)
                {
                    if (RebuildLattice(x, p, m) is { } latHit)
                        return latHit;
                    try
                    {
                        var framed = PrimeFrame(x, p, m);
                        if (WeightedSamplesRationalResidues(framed, p, m) is { } fWsHit)
                            return fWsHit;
                        if (RebuildLattice(framed, p, m) is { } fLatHit)
                            return fLatHit;
                        if (depth == 16 && publish != null && (RecoverPrime(x, p, m) ?? RecoverPrime(framed, p, m)) is { } json)
                        {
                            publish(json);
                            publish = null;
                        }
                    }
                    catch (InvalidDataException) { /* Continue without frame. */ }
                }
                if (depth == 16)
                    break;

                BigInteger mp = m * p;
                BigInteger[] xPred = PredictNextRationalDigits(x, p, m, mp);
                int[] rhs = ComputeScaledResidualModP(xPred, m, p);
                var corr = LiftCorrections(baseField, p, 1, true, rhs) ?? LiftCorrections(baseField, p, 1, false, rhs);
                if (corr == null)
                {
                    rhs = ComputeScaledResidualModP(x, m, p);
                    corr = LiftCorrections(baseField, p, 1, false, rhs);
                    if (corr == null)
                        break;
                    xPred = x;
                }

                BigInteger[] xNext = new BigInteger[x.Length];
                for (int i = 0; i < x.Length; i++)
                    xNext[i] = Canon(xPred[i] + m * corr[0][i], mp);

                int[] rhsNext = ComputeScaledResidualModP(xNext, mp, p);
                if (LiftCorrections(baseField, p, 1, false, rhsNext) == null)
                {
                    if (RepairWithWittJetCarry(xNext, baseField, p, m, mp) is { } repaired)
                        xNext = repaired;
                }

                x = xNext;
                m = mp;
            }
        }
        return null;
    }
}
