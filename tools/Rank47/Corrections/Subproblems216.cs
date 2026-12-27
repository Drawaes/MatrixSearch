#:property PublishAot=false
#:project ../../MatrixMath/MatrixMath.csproj
using System.Numerics;
using System.Text.Json;
using MatrixMath;

static void Check(bool ok, string message)
{
    if (!ok) throw new InvalidDataException(message);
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
            if (legs == 3) a3++;
            else if (legs == 2) a2++;
            else if (legs == 1) a1++;
            else a0++;
        }
        if (a3 < 7) { defCount++; totDef += 7 - a3; }
        if (a3 < minAct) { minAct = a3; worstB = b; w3 = a3; w2 = a2; w1 = a1; w0 = a0; }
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
            if (legs == 3) a3++;
            else if (legs == 2) a2++;
            else if (legs == 1) a1++;
            else a0++;
        }
        if (a3 < 7) { defCount++; totDef += 7 - a3; }
        if (a3 < minAct) { minAct = a3; worstB = b; w3 = a3; w2 = a2; w1 = a1; w0 = a0; }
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
    for (int x = 1; x < p; x++) if (v * x % p == 1) return x;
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
                if (!activeOnAll3 && anyNz) outsideNzCols++;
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
            while (piv < rows && m[piv * stride + col] == 0) piv++;
            if (piv == rows) continue;
            if (piv != rk)
                for (int j = col; j < numCols; j++) (m[rk * stride + j], m[piv * stride + j]) = (m[piv * stride + j], m[rk * stride + j]);
            int inv = Inv(m[rk * stride + col], mod);
            for (int j = col; j < numCols; j++) m[rk * stride + j] = m[rk * stride + j] * inv % mod;
            for (int i = rk + 1; i < rows; i++)
            {
                int f = m[i * stride + col];
                if (f == 0) continue;
                for (int j = col; j < numCols; j++) m[i * stride + j] = Mod(m[i * stride + j] - f * m[rk * stride + j], mod);
            }
            rk++;
        }
        return rk;
    }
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
        for (int t = 0; t < 48; t++) got += terms48[t][0][i0] * terms48[t][1][i1] * terms48[t][2][i2];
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
        Check(pAudit.DeficientCount == 0 && pAudit.MinActive >= 7, $"rank48 F_{p} 216-block control");
    }
    Console.WriteLine($"Rank-48 control verified across all 4,096 rational entries and 216 <2,2,2> subproblems (minActive={qAudit.MinActive}, deficient=0/216 over Q, F7, F11, F13).");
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
        var jac = RestrictedBlockJacobian(flat, p, audit.WorstBlock);
        Console.WriteLine($"Partial [{idx}] '{name}' (F_{p}): deficient={audit.DeficientCount}/216, worst={blockLabels[audit.WorstBlock]}, " +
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

// 3. Optional live checkpoint audit (--checkpoint <path>).
if (args is ["--checkpoint", var cpPath])
{
    using var doc = JsonDocument.Parse(File.ReadAllBytes(cpPath));
    var lanes = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes");
    int totalFeas = 0, passedAll216 = 0;
    foreach (var l in lanes.EnumerateArray())
    {
        int p = l.GetProperty("P").GetInt32();
        int rank = l.GetProperty("Rank").GetInt32();
        string origin = l.GetProperty("Origin").GetString()!;
        int[] feas = l.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        if (feas.Length != 48 * rank) continue;
        totalFeas++;
        var a = AuditMod(feas, p);
        if (a.DeficientCount == 0) passedAll216++;
        if (l.GetProperty("FeasibleErrors").GetInt32() <= 12)
        {
            var jac = a.DeficientCount > 0 ? RestrictedBlockJacobian(feas, p, a.WorstBlock) : (0, 0, 0);
            Console.WriteLine($"  Champion R{rank} F_{p} {origin} (err={l.GetProperty("FeasibleErrors").GetInt32()}): " +
                $"deficient={a.DeficientCount}/216, minActive={a.MinActive}, worst={blockLabels[a.WorstBlock]} " +
                $"(2-leg={a.Active2}, 1-leg={a.Active1}, 0-leg={a.Active0}), outsideJ={jac.Item1}, rkJ={jac.Item2}/{jac.Item3}");
        }
    }
    Console.WriteLine($"Checkpoint '{cpPath}': {passedAll216}/{totalFeas} prime FeasibleBest champions pass all 216 <2,2,2> subproblems.");
}
