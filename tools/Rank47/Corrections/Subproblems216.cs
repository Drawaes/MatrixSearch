#:property PublishAot=false
#:project ../../MatrixMath/MatrixMath.csproj
using System.Text.Json;
using MatrixMath;

static void Check(bool ok, string message)
{
    if (!ok)
        throw new InvalidDataException(message);
}

int[][] pairs =
[
    [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]
];

var blockCoords = new int[216][][];
var blockLabels = new string[216];
{
    int idx = 0;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
            for (int k = 0; k < 6; k++)
            {
                blockLabels[idx] = $"{{{pairs[i][0]},{pairs[i][1]}}}x{{{pairs[j][0]},{pairs[j][1]}}}x{{{pairs[k][0]},{pairs[k][1]}}}";
                blockCoords[idx++] =
                [
                    Rect(pairs[i], pairs[j]),
                    Rect(pairs[j], pairs[k]),
                    Rect(pairs[k], pairs[i]),
                ];
            }

    static int[] Rect(int[] r, int[] c) =>
        [4 * r[0] + c[0], 4 * r[0] + c[1], 4 * r[1] + c[0], 4 * r[1] + c[1]];
}

(int MinActive, int DeficientCount, int TotalDeficit, int WorstBlock, int Active3, int Active2, int Active1, int Active0)
    AuditRational(Rational[][][] terms)
{
    int rCount = terms.Length;
    int minAct = rCount + 1, defCount = 0, totDef = 0, worstB = 0;
    int w3 = 0, w2 = 0, w1 = 0, w0 = 0;
    for (int b = 0; b < 216; b++)
    {
        var bc = blockCoords[b];
        int a3 = 0, a2 = 0, a1 = 0, a0 = 0;
        for (int t = 0; t < rCount; t++)
        {
            int legs = 0;
            for (int leg = 0; leg < 3; leg++)
            {
                var ca = bc[leg];
                if (terms[t][leg][ca[0]] != 0 || terms[t][leg][ca[1]] != 0 ||
                    terms[t][leg][ca[2]] != 0 || terms[t][leg][ca[3]] != 0)
                    legs++;
            }
            if (legs == 3)
                a3++;
            else if (legs == 2)
                a2++;
            else if (legs == 1)
                a1++;
            else
                a0++;
        }
        if (a3 < 7)
        { defCount++; totDef += 7 - a3; }
        if (a3 < minAct)
        { minAct = a3; worstB = b; w3 = a3; w2 = a2; w1 = a1; w0 = a0; }
    }
    return (minAct, defCount, totDef, worstB, w3, w2, w1, w0);
}

(int MinActive, int DeficientCount, int TotalDeficit, int WorstBlock, int Active3, int Active2, int Active1, int Active0)
    AuditMod(ReadOnlySpan<int> flat, int p)
{
    int rCount = flat.Length / 48;
    int minAct = rCount + 1, defCount = 0, totDef = 0, worstB = 0;
    int w3 = 0, w2 = 0, w1 = 0, w0 = 0;
    for (int b = 0; b < 216; b++)
    {
        var bc = blockCoords[b];
        int a3 = 0, a2 = 0, a1 = 0, a0 = 0;
        for (int t = 0; t < rCount; t++)
        {
            int legs = 0;
            for (int leg = 0; leg < 3; leg++)
            {
                int off = 48 * t + 16 * leg;
                var ca = bc[leg];
                if (Mod(flat[off + ca[0]], p) != 0 || Mod(flat[off + ca[1]], p) != 0 ||
                    Mod(flat[off + ca[2]], p) != 0 || Mod(flat[off + ca[3]], p) != 0)
                    legs++;
            }
            if (legs == 3)
                a3++;
            else if (legs == 2)
                a2++;
            else if (legs == 1)
                a1++;
            else
                a0++;
        }
        if (a3 < 7)
        { defCount++; totDef += 7 - a3; }
        if (a3 < minAct)
        { minAct = a3; worstB = b; w3 = a3; w2 = a2; w1 = a1; w0 = a0; }
    }
    return (minAct, defCount, totDef, worstB, w3, w2, w1, w0);
}

static int Mod(int v, int p)
{
    int r = v % p;
    return r < 0 ? r + p : r;
}

static int Inv(int v, int p)
{
    v = Mod(v, p);
    for (int x = 1; x < p; x++)
    if (v * x % p == 1)
        return x;
    throw new DivideByZeroException();
}

(int OutsideNonzeroCols, int JacRank, int AugRank) RestrictedBlockJacobian(ReadOnlySpan<int> flat, int p, int blockId)
{
    int rCount = flat.Length / 48;
    var bc = blockCoords[blockId];
    var blockCells = new int[64];
    int pos = 0;
    foreach (int u0 in bc[0])
        foreach (int u1 in bc[1])
            foreach (int u2 in bc[2])
                blockCells[pos++] = (u0 << 8) | (u1 << 4) | u2;

    int cols = 48 * rCount;
    int stride = cols + 1;
    int[] mat = new int[64 * stride];
    int outsideNzCols = 0;

    for (int t = 0; t < rCount; t++)
    {
        bool activeOnAll3 = true;
        for (int leg = 0; leg < 3; leg++)
        {
            var ca = bc[leg];
            int off = 48 * t + 16 * leg;
            if (Mod(flat[off + ca[0]], p) == 0 && Mod(flat[off + ca[1]], p) == 0 &&
                Mod(flat[off + ca[2]], p) == 0 && Mod(flat[off + ca[3]], p) == 0)
            {
                activeOnAll3 = false;
                break;
            }
        }

        for (int leg = 0; leg < 3; leg++)
            for (int c = 0; c < 16; c++)
            {
                int colIdx = 48 * t + 16 * leg + c;
                bool anyNz = false;
                for (int row = 0; row < 64; row++)
                {
                    int cell = blockCells[row];
                    int i0 = cell >> 8, i1 = (cell >> 4) & 15, i2 = cell & 15;
                    int val = leg switch
                    {
                        0 => c == i0 ? Mod(flat[48 * t + 16 + i1], p) * Mod(flat[48 * t + 32 + i2], p) % p : 0,
                        1 => c == i1 ? Mod(flat[48 * t + i0], p) * Mod(flat[48 * t + 32 + i2], p) % p : 0,
                        _ => c == i2 ? Mod(flat[48 * t + i0], p) * Mod(flat[48 * t + 16 + i1], p) % p : 0,
                    };
                    if (val != 0)
                    {
                        mat[row * stride + colIdx] = val;
                        anyNz = true;
                    }
                }
                if (!activeOnAll3 && anyNz)
                    outsideNzCols++;
            }
    }

    for (int row = 0; row < 64; row++)
    {
        int u = blockCells[row];
        int i0 = u >> 8, i1 = (u >> 4) & 15, i2 = u & 15;
        int target = (i0 & 3) == (i1 >> 2) && (i1 & 3) == (i2 >> 2) && (i2 & 3) == (i0 >> 2) ? 1 : 0;
        int sum = 0;
        for (int t = 0; t < rCount; t++)
            sum = (sum + Mod(flat[48 * t + i0], p) * Mod(flat[48 * t + 16 + i1], p) % p * Mod(flat[48 * t + 32 + i2], p)) % p;
        mat[row * stride + cols] = Mod(target - sum, p);
    }

    int rkJ = RankSubmatrix(mat, 64, stride, cols, p);
    int rkAug = RankSubmatrix(mat, 64, stride, cols + 1, p);
    return (outsideNzCols, rkJ, rkAug);

    static int RankSubmatrix(int[] src, int rows, int stride, int numCols, int mod)
    {
        int[] m = (int[])src.Clone();
        int rk = 0;
        for (int col = 0; col < numCols && rk < rows; col++)
        {
            int piv = rk;
            while (piv < rows && m[piv * stride + col] == 0)
                piv++;
            if (piv == rows)
                continue;
            if (piv != rk)
                for (int j = col; j < numCols; j++)
                    (m[rk * stride + j], m[piv * stride + j]) = (m[piv * stride + j], m[rk * stride + j]);
            int inv = Inv(m[rk * stride + col], mod);
            for (int j = col; j < numCols; j++)
                m[rk * stride + j] = m[rk * stride + j] * inv % mod;
            for (int i = rk + 1; i < rows; i++)
            {
                int f = m[i * stride + col];
                if (f == 0)
                    continue;
                for (int j = col; j < numCols; j++)
                    m[i * stride + j] = Mod(m[i * stride + j] - f * m[rk * stride + j], mod);
            }
            rk++;
        }
        return rk;
    }
}

static int RankSmallMod(int[] src, int rows, int cols, int p)
{
    if (cols == 0)
        return 0;
    int[] m = (int[])src.Clone();
    int rk = 0;
    for (int c = 0; c < cols && rk < rows; c++)
    {
        int piv = rk;
        while (piv < rows && m[piv * cols + c] == 0)
            piv++;
        if (piv == rows)
            continue;
        if (piv != rk)
            for (int j = c; j < cols; j++)
                (m[rk * cols + j], m[piv * cols + j]) = (m[piv * cols + j], m[rk * cols + j]);
        int inv = Inv(m[rk * cols + c], p);
        for (int j = c; j < cols; j++)
            m[rk * cols + j] = m[rk * cols + j] * inv % p;
        for (int i = rk + 1; i < rows; i++)
        {
            int f = m[i * cols + c];
            if (f == 0)
                continue;
            for (int j = c; j < cols; j++)
                m[i * cols + j] = Mod(m[i * cols + j] - f * m[rk * cols + j], p);
        }
        rk++;
    }
    return rk;
}

int[][] disjointPairSplits = [[0, 5], [1, 4], [2, 3]];

(int SpanDefCount, int PairedDefCount, int RankSumDefCount, int PairedOnlyCount, int SpanOnlyCount, int ExactBlocks, int MinSpan, int MinPaired, int MinRankSum, int PartitionFloor, int StructuralFloor)
    AuditLocalConcisenessAndPairedRank(ReadOnlySpan<int> flat, int p)
{
    int n = flat.Length / 48;
    int spanDef = 0, pairedDef = 0, rankSumDef = 0, pairedOnly = 0, spanOnly = 0, exact = 0;
    int minSpan = 4, minPaired = n + 1, minRankSum = 2 * n + 1;
    int[] blockMinSpan = new int[216];
    int[] blockMinPaired = new int[216];
    int[] blockMinRankSum = new int[216];
    int[] blockInexactFlag = new int[216];
    int[] blockErrs = new int[216];
    int[] actProds = new int[n];
    int[] legMat = new int[4 * Math.Max(1, n)];
    int[] pairMat = new int[16 * Math.Max(1, n)];

    for (int b = 0; b < 216; b++)
    {
        var bc = blockCoords[b];
        int ac = 0;
        for (int t = 0; t < n; t++)
        {
            bool ok = true;
            for (int leg = 0; leg < 3; leg++)
            {
                int off = 48 * t + 16 * leg;
                var ca = bc[leg];
                if (Mod(flat[off + ca[0]], p) == 0 && Mod(flat[off + ca[1]], p) == 0 &&
                    Mod(flat[off + ca[2]], p) == 0 && Mod(flat[off + ca[3]], p) == 0)
                { ok = false; break; }
            }
            if (ok)
                actProds[ac++] = t;
        }

        int bMinS = 4, bMinP = ac, bMinSig = 2 * ac;
        for (int leg = 0; leg < 3; leg++)
        {
            var ca = bc[leg];
            int sig = 0;
            for (int idx = 0; idx < ac; idx++)
            {
                int off = 48 * actProds[idx] + 16 * leg;
                for (int r = 0; r < 4; r++)
                    legMat[r * ac + idx] = Mod(flat[off + ca[r]], p);
                int det2 = (legMat[idx] * legMat[3 * ac + idx] - legMat[ac + idx] * legMat[2 * ac + idx]) % p;
                sig += det2 == 0 ? 1 : 2;
            }
            if (sig < bMinSig)
                bMinSig = sig;
            int sr = RankSmallMod(legMat, 4, ac, p);
            if (sr < bMinS)
                bMinS = sr;

            int bAx = (leg + 1) % 3, cAx = (leg + 2) % 3;
            var cb = bc[bAx];
            var cc = bc[cAx];
            for (int idx = 0; idx < ac; idx++)
            {
                int offB = 48 * actProds[idx] + 16 * bAx;
                int offC = 48 * actProds[idx] + 16 * cAx;
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        pairMat[(4 * j + k) * ac + idx] = Mod(flat[offB + cb[j]], p) * Mod(flat[offC + cc[k]], p) % p;
            }
            int pr = RankSmallMod(pairMat, 16, ac, p);
            if (pr < bMinP)
                bMinP = pr;
        }
        blockMinSpan[b] = bMinS;
        blockMinPaired[b] = Math.Min(7, bMinP);
        blockMinRankSum[b] = Math.Min(8, bMinSig);
        if (bMinS < 4)
            spanDef++;
        if (bMinP < 7)
            pairedDef++;
        if (bMinSig < 8)
            rankSumDef++;
        if (bMinS == 4 && bMinP < 7)
            pairedOnly++;
        if (bMinS < 4 && bMinP >= 7)
            spanOnly++;
        if (bMinS < minSpan)
            minSpan = bMinS;
        if (bMinP < minPaired)
            minPaired = bMinP;
        if (bMinSig < minRankSum)
            minRankSum = bMinSig;

        int bErr = 0;
        foreach (int u0 in bc[0])
            foreach (int u1 in bc[1])
                foreach (int u2 in bc[2])
                {
                    int want = (u0 & 3) == (u1 >> 2) && (u1 & 3) == (u2 >> 2) && (u2 & 3) == (u0 >> 2) ? 1 : 0;
                    int got = 0;
                    for (int idx = 0; idx < ac; idx++)
                    {
                        int t = actProds[idx];
                        got = (got + Mod(flat[48 * t + u0], p) * Mod(flat[48 * t + 16 + u1], p) % p * Mod(flat[48 * t + 32 + u2], p)) % p;
                    }
                    if (Mod(want - got, p) != 0)
                        bErr++;
                }
        blockErrs[b] = bErr;
        if (bErr == 0)
            exact++;
        else
            blockInexactFlag[b] = 1;
        int structLb = Math.Max(2 * (4 - bMinS), Math.Max(7 - Math.Min(7, bMinP), 8 - Math.Min(8, bMinSig)));
        int singleLb = Math.Max(blockInexactFlag[b], structLb);
        Check(bErr >= singleLb, $"Strengthened single-block floor violated on block {b}");
    }

    int bestPartFloor = 0, bestStructFloor = 0;
    for (int pi = 0; pi < 3; pi++)
        for (int pj = 0; pj < 3; pj++)
            for (int pk = 0; pk < 3; pk++)
            {
                int sumLb = 0, sumStruct = 0, sumActual = 0;
                foreach (int ii in disjointPairSplits[pi])
                    foreach (int jj in disjointPairSplits[pj])
                        foreach (int kk in disjointPairSplits[pk])
                        {
                            int b = 36 * ii + 6 * jj + kk;
                            int st = Math.Max(2 * (4 - blockMinSpan[b]), Math.Max(7 - blockMinPaired[b], 8 - blockMinRankSum[b]));
                            sumStruct += st;
                            sumLb += Math.Max(blockInexactFlag[b], st);
                            sumActual += blockErrs[b];
                        }
                Check(sumActual >= sumLb && sumLb >= sumStruct, "Strengthened 27-partition floor violated");
                if (sumLb > bestPartFloor)
                    bestPartFloor = sumLb;
                if (sumStruct > bestStructFloor)
                    bestStructFloor = sumStruct;
            }
    return (spanDef, pairedDef, rankSumDef, pairedOnly, spanOnly, exact, minSpan, minPaired, minRankSum, bestPartFloor, bestStructFloor);
}

// 1. Verify known exact rational rank-48 control passes all 216 <2, 2, 2> restrictions over Q, F_7, F_11, F_13.
{
    using var doc48 = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
    var termsElem = doc48.RootElement.GetProperty("Terms");
    Check(termsElem.GetArrayLength() == 48, "Expected 48 terms in fixtures/rank48.json");
    var terms48 = termsElem.EnumerateArray().Select(t => new[]
    {
        t.GetProperty("U").EnumerateArray().Select(s => Rational.Parse(s.GetString()!)).ToArray(),
        t.GetProperty("V").EnumerateArray().Select(s => Rational.Parse(s.GetString()!)).ToArray(),
        t.GetProperty("W").EnumerateArray().Select(s => Rational.Parse(s.GetString()!)).ToArray(),
    }).ToArray();
    for (int u = 0; u < 4096; u++)
    {
        int i0 = u >> 8, i1 = (u >> 4) & 15, i2 = u & 15;
        Rational want = (i0 & 3) == (i1 >> 2) && (i1 & 3) == (i2 >> 2) && (i2 & 3) == (i0 >> 2) ? 1 : 0;
        Rational got = default;
        for (int t = 0; t < 48; t++)
            got += terms48[t][0][i0] * terms48[t][1][i1] * terms48[t][2][i2];
        Check(got == want, $"rank48 exact entry mismatch at {u}");
    }
    var qAudit = AuditRational(terms48);
    Check(qAudit.DeficientCount == 0 && qAudit.MinActive >= 7, "rank48 Q 216-block control");

    foreach (int p in new[] { 7, 11, 13 })
    {
        int[] mod48 = new int[48 * 48];
        for (int t = 0; t < 48; t++)
            for (int leg = 0; leg < 3; leg++)
                for (int c = 0; c < 16; c++)
                {
                    Rational r = terms48[t][leg][c];
                    int num = (int)((r.Numerator % p + p) % p);
                    int den = (int)((r.Denominator % p + p) % p);
                    mod48[48 * t + 16 * leg + c] = num * Inv(den, p) % p;
                }
        Check(Tensor.Defect(mod48, new PrimeField(p)).All(v => v == 0), $"rank48 F_{p} residual");
        var pAudit = AuditMod(mod48, p);
        var pStrong = AuditLocalConcisenessAndPairedRank(mod48, p);
        Check(pAudit.DeficientCount == 0 && pAudit.MinActive >= 7 &&
            pStrong.SpanDefCount == 0 && pStrong.PairedDefCount == 0 && pStrong.RankSumDefCount == 0 &&
            pStrong.ExactBlocks == 216 && pStrong.MinSpan == 4 && pStrong.MinPaired == 7 && pStrong.MinRankSum >= 8,
            $"rank48 F_{p} 216-block conciseness, paired-rank & rank-sum control");
    }
    Console.WriteLine($"Rank-48 control verified across all 4,096 rational entries and 216 <2,2,2> subproblems (minActive={qAudit.MinActive}, minSpan=4, minPaired=7, minLocalRankSum>=8, exact=216/216 over Q, F7, F11, F13).");
}

// 1b. Verify strict hierarchy witness (Theorem 2(1): |A_b| = 8 >= 7 and s_{b,0}=s_{b,1}=s_{b,2}=4, yet rho_{b,0} = 5 < 7)
//     and sharpness of Theorem 1(2) double-I_4 floor ||Pi_b(T_4 - P)||_0 = 2*(4 - d).
{
    var b0 = blockCoords[0]; // {0,1}x{0,1}x{0,1}
    int[] sepWitness = new int[8 * 48];
    for (int r = 0; r < 4; r++)
    {
        sepWitness[48 * r + b0[0][r]] = 1;
        sepWitness[48 * r + 16 + b0[1][r]] = 1;
        sepWitness[48 * r + 32 + b0[2][r]] = 1;
    }
    for (int m = 0; m < 4; m++)
    {
        int t = 4 + m;
        sepWitness[48 * t + b0[0][m]] = 1;
        sepWitness[48 * t + 16 + b0[1][0]] = 1;
        sepWitness[48 * t + 32 + b0[2][1]] = 1;
    }
    int[] leg0 = new int[4 * 8], leg1 = new int[4 * 8], leg2 = new int[4 * 8], pair0 = new int[16 * 8];
    for (int t = 0; t < 8; t++)
    {
        for (int r = 0; r < 4; r++)
        {
            leg0[r * 8 + t] = sepWitness[48 * t + b0[0][r]];
            leg1[r * 8 + t] = sepWitness[48 * t + 16 + b0[1][r]];
            leg2[r * 8 + t] = sepWitness[48 * t + 32 + b0[2][r]];
        }
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
                pair0[(4 * j + k) * 8 + t] = sepWitness[48 * t + 16 + b0[1][j]] * sepWitness[48 * t + 32 + b0[2][k]];
    }
    Check(RankSmallMod(leg0, 4, 8, 7) == 4 && RankSmallMod(leg1, 4, 8, 7) == 4 && RankSmallMod(leg2, 4, 8, 7) == 4 &&
        RankSmallMod(pair0, 16, 8, 7) == 5, "Theorem 2(1) paired-fails-while-span-passes separation witness");

    // Converse separation witness over every field (Astra's 7-of-9 Z/3Z Latin triples e_i x e_j x e_{(i+j) mod 3}):
    // |A_{b_0}| = 7 >= 7 and rho_{b_0, 0} = rho_{b_0, 1} = rho_{b_0, 2} = 7 >= 7, yet s_{b_0, 0} = s_{b_0, 1} = s_{b_0, 2} = 3 < 4.
    int[] convWitness = new int[7 * 48];
    int cw = 0;
    for (int i = 0; i < 3 && cw < 7; i++)
        for (int j = 0; j < 3 && cw < 7; j++)
        {
            int k = (i + j) % 3;
            convWitness[48 * cw + b0[0][i]] = 1;
            convWitness[48 * cw + 16 + b0[1][j]] = 1;
            convWitness[48 * cw + 32 + b0[2][k]] = 1;
            cw++;
        }
    foreach (int p in new[] { 2, 3, 5, 7, 11, 13 })
    {
        for (int leg = 0; leg < 3; leg++)
        {
            int[] lMat = new int[4 * 7];
            int[] pMat = new int[16 * 7];
            int bAx = (leg + 1) % 3, cAx = (leg + 2) % 3;
            for (int t = 0; t < 7; t++)
            {
                for (int r = 0; r < 4; r++)
                    lMat[r * 7 + t] = convWitness[48 * t + 16 * leg + b0[leg][r]];
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        pMat[(4 * j + k) * 7 + t] = convWitness[48 * t + 16 * bAx + b0[bAx][j]] * convWitness[48 * t + 16 * cAx + b0[cAx][k]];
            }
            Check(RankSmallMod(lMat, 4, 7, p) == 3 && RankSmallMod(pMat, 16, 7, p) == 7,
                $"Theorem 2(1) span-fails-while-paired-passes separation witness failed mod {p}");
        }
    }

    for (int d = 0; d <= 4; d++)
    {
        int[] sharp = new int[Math.Max(1, 2 * d) * 48];
        int pos = 0;
        for (int ij = 0; ij < d; ij++)
        {
            int i = ij / 2, j = ij % 2;
            for (int k = 0; k < 2; k++)
            {
                sharp[48 * pos + 4 * i + j] = 1;
                sharp[48 * pos + 16 + 4 * j + k] = 1;
                sharp[48 * pos + 32 + 4 * k + i] = 1;
                pos++;
            }
        }
        int errB0 = 0;
        foreach (int u0 in b0[0])
            foreach (int u1 in b0[1])
                foreach (int u2 in b0[2])
                {
                    int want = (u0 & 3) == (u1 >> 2) && (u1 & 3) == (u2 >> 2) && (u2 & 3) == (u0 >> 2) ? 1 : 0;
                    int got = 0;
                    for (int t = 0; t < pos; t++)
                        got = (got + sharp[48 * t + u0] * sharp[48 * t + 16 + u1] * sharp[48 * t + 32 + u2]) % 7;
                    if (Mod(want - got, 7) != 0)
                        errB0++;
                }
        Check(errB0 == 2 * (4 - d), $"Theorem 1(2) double-I_4 sharpness failed at d={d}");
    }

    // Theorem 3(1) universal 7-term separation witness over every field F (including char F = 2):
    // |A_{b_0}| = 7 >= 7, s = (4,4,4), rho = (7,7,7), yet sigma_{b_0, 0} = 7 < 8 (sigma = (7,9,9)).
    int[] rankSumWitness = new int[7 * 48];
    for (int r = 0; r < 4; r++)
    {
        rankSumWitness[48 * r + b0[0][r]] = 1;
        rankSumWitness[48 * r + 16 + b0[1][r]] = 1;
        rankSumWitness[48 * r + 32 + b0[2][r]] = 1;
    }
    rankSumWitness[48 * 4 + b0[0][0]] = 1;
    rankSumWitness[48 * 4 + 16 + b0[1][0]] = 1;
    rankSumWitness[48 * 4 + 16 + b0[1][3]] = 1;
    rankSumWitness[48 * 4 + 32 + b0[2][1]] = 1;
    rankSumWitness[48 * 5 + b0[0][1]] = 1;
    rankSumWitness[48 * 5 + 16 + b0[1][2]] = 1;
    rankSumWitness[48 * 5 + 32 + b0[2][0]] = 1;
    rankSumWitness[48 * 5 + 32 + b0[2][3]] = 1;
    rankSumWitness[48 * 6 + b0[0][2]] = 1;
    rankSumWitness[48 * 6 + 16 + b0[1][1]] = 1;
    rankSumWitness[48 * 6 + 16 + b0[1][2]] = 1;
    rankSumWitness[48 * 6 + 32 + b0[2][1]] = 1;
    rankSumWitness[48 * 6 + 32 + b0[2][2]] = 1;

    foreach (int p in new[] { 2, 3, 5, 7, 11, 13 })
    {
        int[] sigs = new int[3];
        for (int leg = 0; leg < 3; leg++)
        {
            int[] lMat = new int[4 * 7];
            int[] pMat = new int[16 * 7];
            int bAx = (leg + 1) % 3, cAx = (leg + 2) % 3;
            for (int t = 0; t < 7; t++)
            {
                for (int r = 0; r < 4; r++)
                    lMat[r * 7 + t] = rankSumWitness[48 * t + 16 * leg + b0[leg][r]];
                int det2 = (lMat[t] * lMat[21 + t] - lMat[7 + t] * lMat[14 + t]) % p;
                sigs[leg] += det2 == 0 ? 1 : 2;
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        pMat[(4 * j + k) * 7 + t] = rankSumWitness[48 * t + 16 * bAx + b0[bAx][j]] * rankSumWitness[48 * t + 16 * cAx + b0[cAx][k]];
            }
            Check(RankSmallMod(lMat, 4, 7, p) == 4 && RankSmallMod(pMat, 16, 7, p) == 7,
                $"Theorem 3(1) witness failed span=4 or paired=7 mod {p}");
        }
        Check(sigs[0] == 7 && sigs[1] == 9 && sigs[2] == 9, $"Theorem 3(1) witness local rank sums mismatch mod {p}");
    }
    Console.WriteLine("Verified Theorem 1(2) double-I_4 sharpness (d=0..4), Theorem 2(1) bidirectional complementary separation, and Theorem 3(1) universal local 2x2 rank-sum separation (s=(4,4,4), rho=(7,7,7), sigma=(7,9,9)).");
}

// 2. Verify all four 47-product 61-monomial partial identities fail Winograd's <2, 2, 2> bound
//    and exhibit zero first-order Jacobian contributions on outside products of Protected F7 Split.
{
    string[] names = ["Protected F7 Split", "Protected F7 Skew", "Prime lane F7 Skew", "Prime lane F11 Split"];
    using var docPart = JsonDocument.Parse(File.ReadAllBytes("fixtures/partial.json"));
    int idx = 0;
    foreach (var row in docPart.RootElement.EnumerateArray())
    {
        string name = idx < names.Length ? names[idx] : $"{row.GetProperty("section").GetString()}/{row.GetProperty("index").GetInt32()}";
        int p = row.GetProperty("p").GetInt32();
        int[][][] raw = row.GetProperty("terms").Deserialize<int[][][]>()!;
        Check(raw.Length == 47, $"partial {name} term count");
        int[] flat = raw.SelectMany(t => t.SelectMany(l => l)).ToArray();
        var audit = AuditMod(flat, p);
        var strong = AuditLocalConcisenessAndPairedRank(flat, p);
        var jac = RestrictedBlockJacobian(flat, p, audit.WorstBlock);
        Console.WriteLine($"Partial [{idx}] '{name}' (F_{p}): actDef={audit.DeficientCount}/216, spanDef={strong.SpanDefCount}/216, pairedDef={strong.PairedDefCount}/216, exact={strong.ExactBlocks}/216, partFloor={strong.PartitionFloor}, worst={blockLabels[audit.WorstBlock]}, " +
            $"active={audit.Active3}/7 (2-leg={audit.Active2}, 1-leg={audit.Active1}, 0-leg={audit.Active0}), " +
            $"outsideJCols={jac.OutsideNonzeroCols}, rk(J|_b)={jac.JacRank} < rk([J|_b|R|_b])={jac.AugRank}.");
        Check(audit.DeficientCount >= 1 && audit.MinActive < 7, $"partial {name} must have <7 active products on a 2x2x2 block");
        Check(jac.JacRank < jac.AugRank, $"partial {name} restricted linear repair should be obstructed");
        if (idx == 0)
        {
            // Protected F7 Split: block {0,2}x{0,2}x{1,3}, 5 active, 0 two-leg, 21 one-leg (2 vanishing legs), 21 zero-leg (3 vanishing legs).
            Check(audit.Active3 == 5 && audit.Active2 == 0 &&
                audit.Active1 == 21 && audit.Active0 == 21 && jac.OutsideNonzeroCols == 0,
                "Protected F7 Split frozen 42-product core structure");
        }
        idx++;
    }
    Check(idx == 4, "Expected 4 partial identities");
}

// 2b. Verify all six committed rank 40-45 four-law structural seeds (fixtures/field/clean_lower40_45.json)
//     and verify Theorem 4 (exact bilinearity of secant normal-bundle projection under multi-product 2-leg + 1-leg helper updates).
if (File.Exists("fixtures/field/clean_lower40_45.json"))
{
    using var cleanDoc = JsonDocument.Parse(File.ReadAllBytes("fixtures/field/clean_lower40_45.json"));
    var cleanLanes = cleanDoc.RootElement.GetProperty("Live").GetProperty("PrimeLanes");
    int cleanCount = 0;
    foreach (var row in cleanLanes.EnumerateArray())
    {
        int p = row.GetProperty("P").GetInt32();
        int rank = row.GetProperty("Rank").GetInt32();
        string origin = row.GetProperty("Origin").GetString()!;
        int[] flat = row.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        Check(flat.Length == 48 * rank && rank is >= 40 and <= 46, $"clean seed {origin} R{rank} dimensions");
        var act = AuditMod(flat, p);
        var loc = AuditLocalConcisenessAndPairedRank(flat, p);
        Check(act.DeficientCount == 0 && loc.SpanDefCount == 0 && loc.PairedDefCount == 0 && loc.RankSumDefCount == 0,
            $"clean seed {origin} R{rank} mod {p} failed 0/0/0/0 four-law check");

        // Verify global matrix-rank sums >= 64 and leg spans == 16 on all three modes.
        for (int a = 0; a < 3; a++)
        {
            int[] legMat = new int[16 * rank];
            int rkSum = 0;
            for (int t = 0; t < rank; t++)
            {
                int[] m4 = new int[16];
                for (int c = 0; c < 16; c++)
                {
                    int v = Mod(flat[48 * t + 16 * a + c], p);
                    m4[c] = v;
                    legMat[c * rank + t] = v;
                }
                rkSum += RankSmallMod(m4, 4, 4, p);
            }
            Check(rkSum >= 64 && RankSmallMod(legMat, 16, rank, p) == 16,
                $"clean seed {origin} R{rank} mod {p} mode {a} failed global span or >=64 rank sum");
            int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
            int[] pairMat = new int[256 * rank];
            for (int t = 0; t < rank; t++)
                for (int ib = 0; ib < 16; ib++)
                {
                    int bv = Mod(flat[48 * t + 16 * bAx + ib], p);
                    if (bv == 0)
                        continue;
                    for (int ic = 0; ic < 16; ic++)
                        pairMat[(16 * ib + ic) * rank + t] = bv * Mod(flat[48 * t + 16 * cAx + ic], p) % p;
                }
            Check(RankSmallMod(pairMat, 256, rank, p) == rank,
                $"clean seed {origin} R{rank} mod {p} mode {a} failed paired-column rank {rank}");
        }

        // On the first seed (R40 F_7 tied/H8), verify Theorem 4 algebraically on an explicit left-null vector w^T J(x) = 0:
        // applying simultaneous 2-leg perturbations on 4 products plus 1-leg perturbations on 8 disjoint helper products
        // changes w^T (T_4 - P) by the exact sum of the 4 quadratic bilinear terms (zero linear helper or cubic leakage).
        if (cleanCount == 0)
        {
            int r0 = rank;
            int colsJ = 48 * r0;
            int[] jT = new int[colsJ * 4096];
            for (int t = 0; t < r0; t++)
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int shA = 8 - 4 * a, shB = 8 - 4 * b, shC = 8 - 4 * c;
                    for (int ia = 0; ia < 16; ia++)
                    {
                        int rowJ = (48 * t + 16 * a + ia) * 4096;
                        for (int jb = 0; jb < 16; jb++)
                        {
                            int bv = Mod(flat[48 * t + 16 * b + jb], p);
                            if (bv == 0)
                                continue;
                            for (int kc = 0; kc < 16; kc++)
                            {
                                int cv = Mod(flat[48 * t + 16 * c + kc], p);
                                if (cv == 0)
                                    continue;
                                int cell = (ia << shA) | (jb << shB) | (kc << shC);
                                jT[rowJ + cell] = (jT[rowJ + cell] + bv * cv) % p;
                            }
                        }
                    }
                }
            // Extract a nonzero left-null vector w in ker(J(x)^T) via RREF on J(x)^T (colsJ x 4096).
            int[] pivCol = new int[colsJ];
            bool[] isPiv = new bool[4096];
            int rkJ = 0;
            for (int col = 0; col < 4096 && rkJ < colsJ; col++)
            {
                int piv = rkJ;
                while (piv < colsJ && jT[piv * 4096 + col] == 0)
                    piv++;
                if (piv == colsJ)
                    continue;
                if (piv != rkJ)
                    for (int j = col; j < 4096; j++)
                        (jT[rkJ * 4096 + j], jT[piv * 4096 + j]) = (jT[piv * 4096 + j], jT[rkJ * 4096 + j]);
                int invP = Inv(jT[rkJ * 4096 + col], p);
                for (int j = col; j < 4096; j++)
                    jT[rkJ * 4096 + j] = jT[rkJ * 4096 + j] * invP % p;
                for (int i = 0; i < colsJ; i++)
                {
                    if (i == rkJ || jT[i * 4096 + col] == 0)
                        continue;
                    int f = jT[i * 4096 + col];
                    for (int j = col; j < 4096; j++)
                        jT[i * 4096 + j] = Mod(jT[i * 4096 + j] - f * jT[rkJ * 4096 + j], p);
                }
                pivCol[rkJ++] = col;
                isPiv[col] = true;
            }
            int freeCell = Array.FindIndex(isPiv, v => !v);
            Check(freeCell >= 0, "Expected non-empty ker(J^T)");
            int[] wVec = new int[4096];
            wVec[freeCell] = 1;
            for (int i = 0; i < rkJ; i++)
                wVec[pivCol[i]] = Mod(-jT[i * 4096 + freeCell], p);

            int EvalWResidual(ReadOnlySpan<int> cand)
            {
                int acc = 0;
                for (int u = 0; u < 4096; u++)
                {
                    if (wVec[u] == 0)
                        continue;
                    int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                    bool isTgt = (u0 & 3) == (u1 >> 2) && (u1 & 3) == (u2 >> 2) && (u2 & 3) == (u0 >> 2);
                    int got = 0;
                    for (int t = 0; t < r0; t++)
                        got = (got + Mod(cand[48 * t + u0], p) * Mod(cand[48 * t + 16 + u1], p) % p * Mod(cand[48 * t + 32 + u2], p)) % p;
                    int rVal = Mod((isTgt ? 1 : 0) - got, p);
                    acc = (acc + wVec[u] * rVal) % p;
                }
                return acc;
            }

            int baseProj = EvalWResidual(flat);
            int[] pert = flat.ToArray();
            int quadSum = 0;
            for (int t = 0; t < 4; t++)
            {
                int ca = (3 * t + 1) & 15, cb = (5 * t + 2) & 15;
                int da = 2 + (t % (p - 2)), db = 1 + ((2 * t + 1) % (p - 1));
                pert[48 * t + ca] = (pert[48 * t + ca] + da) % p;
                pert[48 * t + 16 + cb] = (pert[48 * t + 16 + cb] + db) % p;
                for (int kc = 0; kc < 16; kc++)
                {
                    int cv = Mod(flat[48 * t + 32 + kc], p);
                    if (cv == 0)
                        continue;
                    int cell = (ca << 8) | (cb << 4) | kc;
                    quadSum = (quadSum + wVec[cell] * (da * db % p) * cv) % p;
                }
            }
            for (int h = 4; h < 12; h++)
            {
                int ax = h % 3;
                for (int c = 0; c < 16; c++)
                    pert[48 * h + 16 * ax + c] = (pert[48 * h + 16 * ax + c] + ((h + c) % p)) % p;
            }
            int newProj = EvalWResidual(pert);
            Check(newProj == Mod(baseProj - quadSum, p), "Theorem 4 multi-product normal-bundle bilinearity identity failed");
        }
        cleanCount++;
    }
    Check(cleanCount == 12, $"Expected 12 lower-rank four-law clean seeds, got {cleanCount}");
    Console.WriteLine($"Verified all {cleanCount} rank 40-46 four-law (0/0/0/0) seeds in fixtures/field/clean_lower40_45.json and Theorem 4 normal-bundle bilinearity.");
}

// 3. Optional live checkpoint audit (--checkpoint <path>):
//    audits ALL retained champion slots (FeasibleBest, RepairBest, BlockBest, ExactBlockBest, CrossBest, and ParetoFrontier)
//    across BOTH working and restored BasisInv frames, reporting lowest-error FeasibleBest leaders and archive-wide extrema.
if (args is ["--checkpoint", var cpPath])
{
    int[] UnapplyFrameLocal(ReadOnlySpan<int> y, int[]? basisInv, int p)
    {
        if (basisInv is not { Length: 48 })
            return y.ToArray();
        bool id = true;
        for (int a = 0; a < 3 && id; a++)
            for (int i = 0; i < 4 && id; i++)
                for (int j = 0; j < 4 && id; j++)
                    if (basisInv[16 * a + 4 * i + j] != (i == j ? 1 : 0))
                        id = false;
        if (id)
            return y.ToArray();

        int[] hFwd = new int[48];
        for (int a = 0; a < 3; a++)
        {
            int[] aug = new int[32];
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 4; j++)
                    aug[8 * i + j] = Mod(basisInv[16 * a + 4 * i + j], p);
                aug[8 * i + 4 + i] = 1;
            }
            for (int col = 0; col < 4; col++)
            {
                int piv = col;
                while (piv < 4 && aug[8 * piv + col] == 0)
                    piv++;
                if (piv == 4)
                    return y.ToArray();
                if (piv != col)
                    for (int j = col; j < 8; j++)
                        (aug[8 * col + j], aug[8 * piv + j]) = (aug[8 * piv + j], aug[8 * col + j]);
                int inv = Inv(aug[8 * col + col], p);
                for (int j = col; j < 8; j++)
                    aug[8 * col + j] = aug[8 * col + j] * inv % p;
                for (int i = 0; i < 4; i++)
                {
                    if (i == col || aug[8 * i + col] == 0)
                        continue;
                    int f = aug[8 * i + col];
                    for (int j = col; j < 8; j++)
                        aug[8 * i + j] = Mod(aug[8 * i + j] - f * aug[8 * col + j], p);
                }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    hFwd[16 * a + 4 * i + j] = aug[8 * i + 4 + j];
        }

        int[] orig = new int[y.Length];
        int[] tmp = new int[16];
        for (int t = 0; t < y.Length; t += 48)
            for (int a = 0; a < 3; a++)
            {
                int lBase = 16 * a, rBase = 16 * ((a + 1) % 3), mBase = t + 16 * a;
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        int s = 0;
                        for (int k = 0; k < 4; k++)
                            s += basisInv[lBase + 4 * i + k] * y[mBase + 4 * k + j];
                        tmp[4 * i + j] = Mod(s, p);
                    }
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        int s = 0;
                        for (int k = 0; k < 4; k++)
                            s += tmp[4 * i + k] * hFwd[rBase + 4 * k + j];
                        orig[mBase + 4 * i + j] = Mod(s, p);
                    }
            }
        return orig;
    }

    (int Errors, int TargetHoles, int OffTargetErrors, int[] CfRanks) EvalTensorAndCrossLocal(ReadOnlySpan<int> flat, int p)
    {
        int n = flat.Length / 48;
        int errors = 0, holes = 0, offTarget = 0;
        int[][] cf = [new int[64 * 64], new int[64 * 64], new int[64 * 64]];
        for (int u = 0; u < 4096; u++)
        {
            int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
            bool isTarget = (u0 & 3) == (u1 >> 2) && (u1 & 3) == (u2 >> 2) && (u2 & 3) == (u0 >> 2);
            int got = 0;
            for (int t = 0; t < n; t++)
            {
                int v0 = Mod(flat[48 * t + u0], p);
                if (v0 == 0)
                    continue;
                int v1 = Mod(flat[48 * t + 16 + u1], p);
                if (v1 == 0)
                    continue;
                int v2 = Mod(flat[48 * t + 32 + u2], p);
                if (v2 == 0)
                    continue;
                got = (got + v0 * v1 % p * v2) % p;
            }
            int want = isTarget ? 1 : 0;
            if (got != want)
            {
                errors++;
                if (isTarget)
                    holes++;
                else
                    offTarget++;
            }
            if (got != 0)
            {
                int r0 = ((u0 >> 2) << 4) | u1, c0 = ((u2 & 3) << 4) | ((u0 & 3) << 2) | (u2 >> 2);
                int r1 = ((u1 >> 2) << 4) | u2, c1 = ((u0 & 3) << 4) | ((u1 & 3) << 2) | (u0 >> 2);
                int r2 = ((u2 >> 2) << 4) | u0, c2 = ((u1 & 3) << 4) | ((u2 & 3) << 2) | (u1 >> 2);
                cf[0][64 * r0 + c0] = got;
                cf[1][64 * r1 + c1] = got;
                cf[2][64 * r2 + c2] = got;
            }
        }
        int[] cfRks = [RankSmallMod(cf[0], 64, 64, p), RankSmallMod(cf[1], 64, 64, p), RankSmallMod(cf[2], 64, 64, p)];
        Check(errors >= 64 - cfRks.Min(), "Cross-flattening error floor violated");
        return (errors, holes, offTarget, cfRks);
    }

    using var doc = JsonDocument.Parse(File.ReadAllBytes(cpPath));
    var lanes = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes");
    int totalFeas = 0, feasPassedAll216Act = 0, distinctRecords = 0, distinctDualAct0 = 0, distinctDualSpan0 = 0, distinctDualPaired0 = 0, distinctDualRankSum0 = 0;
    int lowerDistinct = 0, lowerDualAct0 = 0, lowerDualSpan0 = 0, lowerDualPaired0 = 0, lowerDualRankSum0 = 0;
    var seenHashes = new HashSet<string>(StringComparer.Ordinal);
    var records = new List<(int Rank, int P, string Origin, string Slot, int Errors, int TargetHoles, int OffTarget,
        int DualActDef, int DualSpanDef, int DualPairedDef, int DualRankSumDef, int WorkExact, int WorkFloor, int StructFloor, int[] CfRanks)>();

    foreach (var l in lanes.EnumerateArray())
    {
        int p = l.GetProperty("P").GetInt32();
        int rank = l.GetProperty("Rank").GetInt32();
        string origin = l.GetProperty("Origin").GetString()!;
        int[]? basisInv = l.TryGetProperty("BasisInv", out var biElem) ? biElem.Deserialize<int[]>() : null;

        var slotList = new List<(string Name, int[] Factors)>();
        foreach (string sName in new[] { "FeasibleBest", "RepairBest", "BlockBest", "ExactBlockBest", "CrossBest", "CleanBest", "CleanAlt" })
        {
            if (l.TryGetProperty(sName, out var sElem) && sElem.ValueKind == JsonValueKind.Array && sElem.GetArrayLength() == 48 * rank)
                slotList.Add((sName, sElem.Deserialize<int[]>()!));
        }
        if (l.TryGetProperty("ParetoFrontier", out var pfElem) && pfElem.ValueKind == JsonValueKind.Array)
        {
            int pi = 0;
            foreach (var pt in pfElem.EnumerateArray())
            {
                if (pt.TryGetProperty("Factors", out var fElem) && fElem.GetArrayLength() == 48 * rank)
                    slotList.Add(($"Pareto[{pi}]", fElem.Deserialize<int[]>()!));
                pi++;
            }
        }

        foreach (var (slotName, arr) in slotList)
        {
            if (slotName == "FeasibleBest")
            {
                totalFeas++;
                var fa = AuditMod(arr, p);
                if (fa.DeficientCount == 0)
                    feasPassedAll216Act++;
            }
            int[] origArr = UnapplyFrameLocal(arr, basisInv, p);
            byte[] keyBytes = new byte[2 + arr.Length + origArr.Length];
            keyBytes[0] = (byte)p;
            keyBytes[1] = (byte)rank;
            for (int i = 0; i < arr.Length; i++)
                keyBytes[2 + i] = (byte)Mod(arr[i], p);
            for (int i = 0; i < origArr.Length; i++)
                keyBytes[2 + arr.Length + i] = (byte)Mod(origArr[i], p);
            string hKey = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(keyBytes));
            if (!seenHashes.Add(hKey))
                continue;

            distinctRecords++;
            var actWork = AuditMod(arr, p);
            var actOrig = AuditMod(origArr, p);
            var strWork = AuditLocalConcisenessAndPairedRank(arr, p);
            var strOrig = AuditLocalConcisenessAndPairedRank(origArr, p);
            var tenWork = EvalTensorAndCrossLocal(arr, p);
            Check(tenWork.Errors >= strWork.PartitionFloor, "Working-frame 27-partition floor exceeded actual errors");

            int dualAct = Math.Max(actWork.DeficientCount, actOrig.DeficientCount);
            int dualSpan = Math.Max(strWork.SpanDefCount, strOrig.SpanDefCount);
            int dualPaired = Math.Max(strWork.PairedDefCount, strOrig.PairedDefCount);
            int dualRankSum = Math.Max(strWork.RankSumDefCount, strOrig.RankSumDefCount);
            bool isLower = rank <= 46;
            if (isLower)
                lowerDistinct++;
            if (dualAct == 0)
            {
                distinctDualAct0++;
                if (isLower)
                    lowerDualAct0++;
                if (dualSpan == 0)
                {
                    distinctDualSpan0++;
                    if (isLower)
                        lowerDualSpan0++;
                    if (dualPaired == 0)
                    {
                        distinctDualPaired0++;
                        if (isLower)
                            lowerDualPaired0++;
                        if (dualRankSum == 0)
                        {
                            distinctDualRankSum0++;
                            if (isLower)
                                lowerDualRankSum0++;
                        }
                    }
                }
            }
            records.Add((rank, p, origin, slotName, tenWork.Errors, tenWork.TargetHoles, tenWork.OffTargetErrors,
                dualAct, dualSpan, dualPaired, dualRankSum, strWork.ExactBlocks, strWork.PartitionFloor, strWork.StructuralFloor, tenWork.CfRanks));
        }
    }

    Console.WriteLine($"Checkpoint '{cpPath}': {distinctRecords} distinct retained records (R40-46: {lowerDistinct}; " +
        $"R40-46 dual-frame act=0: {lowerDualAct0}, +span=0: {lowerDualSpan0}, +paired=0: {lowerDualPaired0}, +rankSum=0: {lowerDualRankSum0}; " +
        $"all-ranks act=0: {distinctDualAct0}, +span=0: {distinctDualSpan0}, +paired=0: {distinctDualPaired0}, +rankSum=0: {distinctDualRankSum0}).");
    foreach (int rk in records.Select(r => r.Rank).Distinct().OrderByDescending(r => r))
    {
        var atRk = records.Where(r => r.Rank == rk).ToArray();
        var minErrRec = atRk.OrderBy(r => r.Errors).ThenBy(r => r.DualActDef).ThenBy(r => r.DualSpanDef).First();
        var maxExactRec = atRk.OrderByDescending(r => r.WorkExact).ThenBy(r => r.DualActDef).ThenBy(r => r.Errors).First();
        var bestBlockRec = atRk.OrderBy(r => r.DualActDef).ThenBy(r => r.DualSpanDef).ThenBy(r => r.DualPairedDef).ThenBy(r => r.DualRankSumDef).ThenBy(r => r.Errors).First();
        Console.WriteLine($"  R{rk} lowestErr: {minErrRec.Errors} ({minErrRec.TargetHoles} holes + {minErrRec.OffTarget} off, F_{minErrRec.P} {minErrRec.Origin} {minErrRec.Slot}, " +
            $"cf=({string.Join(',', minErrRec.CfRanks)}), exact={minErrRec.WorkExact}/216, dualActDef={minErrRec.DualActDef}, dualSpanDef={minErrRec.DualSpanDef}, dualPairedDef={minErrRec.DualPairedDef}, dualRankSumDef={minErrRec.DualRankSumDef}, floor={minErrRec.WorkFloor})");
        Console.WriteLine($"  R{rk} archiveExtrema: maxExact={maxExactRec.WorkExact}/216 (F_{maxExactRec.P} {maxExactRec.Origin} {maxExactRec.Slot}, err={maxExactRec.Errors}); " +
            $"bestDualBlock=(actDef={bestBlockRec.DualActDef}, spanDef={bestBlockRec.DualSpanDef}, pairedDef={bestBlockRec.DualPairedDef}, rankSumDef={bestBlockRec.DualRankSumDef}, exact={bestBlockRec.WorkExact}/216, " +
            $"err={bestBlockRec.Errors} [{bestBlockRec.TargetHoles} holes + {bestBlockRec.OffTarget} off], cf=({string.Join(',', bestBlockRec.CfRanks)}), floor={bestBlockRec.WorkFloor}/{bestBlockRec.StructFloor}, F_{bestBlockRec.P} {bestBlockRec.Origin} {bestBlockRec.Slot})");
    }
}
