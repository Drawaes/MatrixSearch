#:property PublishAot=false
#:project ../../MatrixMath/MatrixMath.csproj
using System.Text.Json;
using MatrixMath;

static void Check(bool ok, string message)
{
    if (!ok)
        throw new InvalidDataException(message);
}

static int Mod(int v, int p)
{
    int r = v % p;
    return r < 0 ? r + p : r;
}

static int ModInv(int a, int p)
{
    int m = Mod(a, p);
    Check(m != 0, $"Zero has no inverse mod {p}.");
    int res = 1, b = m, e = p - 2;
    while (e > 0)
    {
        if ((e & 1) != 0)
            res = res * b % p;
        b = b * b % p;
        e >>= 1;
    }
    return res;
}

int[] target4096 = new int[4096];
for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++)
        {
            int a = 4 * i + j, b = 4 * j + k, c = 4 * k + i;
            target4096[(a << 8) | (b << 4) | c] = 1;
        }

int[][] pairs =
[
    [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]
];

var blockCoords = new int[216][][];
{
    int idx = 0;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
            for (int k = 0; k < 6; k++)
            {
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

(int Axis, int I, int J, int Sign)[] shearPanel8 =
[
    (0, 1, 2, -1),
    (1, 3, 0, +1),
    (1, 2, 0, +1),
    (0, 0, 2, +1),
    (0, 3, 2, +1),
    (2, 2, 0, -1),
    (0, 0, 1, -1),
    (0, 2, 0, -1),
];

int[] ComputeResidual(ReadOnlySpan<int> x, int p)
{
    int[] res = new int[4096];
    for (int u = 0; u < 4096; u++)
        res[u] = target4096[u];
    int n = x.Length / 48;
    for (int t = 0; t < n; t++)
    {
        int baseT = 48 * t;
        for (int a = 0; a < 16; a++)
        {
            int va = Mod(x[baseT + a], p);
            if (va == 0)
                continue;
            for (int b = 0; b < 16; b++)
            {
                int vb = Mod(x[baseT + 16 + b], p);
                if (vb == 0)
                    continue;
                int vab = va * vb % p;
                int cellAB = (a << 8) | (b << 4);
                for (int c = 0; c < 16; c++)
                {
                    int vc = Mod(x[baseT + 32 + c], p);
                    if (vc != 0)
                        res[cellAB | c] = Mod(res[cellAB | c] - vab * vc, p);
                }
            }
        }
    }
    return res;
}

bool IsBlockClean4Law(ReadOnlySpan<int> x, int p, int blockIdx, ReadOnlySpan<int> inv)
{
    var bc = blockCoords[blockIdx];
    int n = x.Length / 48;
    Span<int> actL0 = stackalloc int[256];
    Span<int> actL1 = stackalloc int[256];
    Span<int> actL2 = stackalloc int[256];
    int actCount = 0;

    for (int t = 0; t < n; t++)
    {
        int bt = 48 * t;
        int l00 = Mod(x[bt + bc[0][0]], p), l01 = Mod(x[bt + bc[0][1]], p), l02 = Mod(x[bt + bc[0][2]], p), l03 = Mod(x[bt + bc[0][3]], p);
        if ((l00 | l01 | l02 | l03) == 0)
            continue;
        int l10 = Mod(x[bt + 16 + bc[1][0]], p), l11 = Mod(x[bt + 16 + bc[1][1]], p), l12 = Mod(x[bt + 16 + bc[1][2]], p), l13 = Mod(x[bt + 16 + bc[1][3]], p);
        if ((l10 | l11 | l12 | l13) == 0)
            continue;
        int l20 = Mod(x[bt + 32 + bc[2][0]], p), l21 = Mod(x[bt + 32 + bc[2][1]], p), l22 = Mod(x[bt + 32 + bc[2][2]], p), l23 = Mod(x[bt + 32 + bc[2][3]], p);
        if ((l20 | l21 | l22 | l23) == 0)
            continue;
        int o = 4 * actCount++;
        actL0[o] = l00; actL0[o + 1] = l01; actL0[o + 2] = l02; actL0[o + 3] = l03;
        actL1[o] = l10; actL1[o + 1] = l11; actL1[o + 2] = l12; actL1[o + 3] = l13;
        actL2[o] = l20; actL2[o + 1] = l21; actL2[o + 2] = l22; actL2[o + 3] = l23;
    }

    if (actCount < 7)
        return false;

    Span<int> b4 = stackalloc int[16];
    Span<int> v4 = stackalloc int[4];
    Span<int> b16 = stackalloc int[256];
    Span<byte> hasPiv = stackalloc byte[16];
    Span<int> row = stackalloc int[16];

    for (int mode = 0; mode < 3; mode++)
    {
        ReadOnlySpan<int> cur = mode == 0 ? actL0 : mode == 1 ? actL1 : actL2;
        ReadOnlySpan<int> p1 = mode == 0 ? actL1 : mode == 1 ? actL2 : actL0;
        ReadOnlySpan<int> p2 = mode == 0 ? actL2 : mode == 1 ? actL0 : actL1;

        int rkSum = 0;
        b4.Clear();
        int span4 = 0;
        for (int r = 0; r < actCount; r++)
        {
            int o = 4 * r;
            int a0 = cur[o], a1 = cur[o + 1], a2 = cur[o + 2], a3 = cur[o + 3];
            int det = Mod(a0 * a3 - a1 * a2, p);
            rkSum += det != 0 ? 2 : 1;

            if (span4 < 4)
            {
                v4[0] = a0; v4[1] = a1; v4[2] = a2; v4[3] = a3;
                for (int c = 0; c < 4; c++)
                {
                    if (v4[c] == 0)
                        continue;
                    if (b4[4 * c + c] == 0)
                    {
                        int s = inv[v4[c]];
                        for (int k = c; k < 4; k++)
                            b4[4 * c + k] = v4[k] * s % p;
                        span4++;
                        break;
                    }
                    int mul = p - v4[c];
                    for (int k = c; k < 4; k++)
                        v4[k] = (v4[k] + mul * b4[4 * c + k]) % p;
                }
            }
        }
        if (span4 < 4 || rkSum < 8)
            return false;

        b16.Clear();
        hasPiv.Clear();
        int rk16 = 0;
        for (int r = 0; r < actCount && rk16 < 7; r++)
        {
            int o = 4 * r;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    row[4 * i + j] = p1[o + i] * p2[o + j] % p;
            for (int c = 0; c < 16; c++)
            {
                int val = row[c];
                if (val == 0)
                    continue;
                if (hasPiv[c] == 0)
                {
                    hasPiv[c] = 1;
                    int s = inv[val];
                    for (int k = c; k < 16; k++)
                        b16[16 * c + k] = row[k] * s % p;
                    rk16++;
                    break;
                }
                int mul = p - val;
                for (int k = c; k < 16; k++)
                    row[k] = (row[k] + mul * b16[16 * c + k]) % p;
            }
        }
        if (rk16 < 7)
            return false;
    }

    return true;
}

int CountExactBlocks(ReadOnlySpan<int> res)
{
    int exact = 0;
    for (int b = 0; b < 216; b++)
    {
        var bc = blockCoords[b];
        bool ok = true;
        for (int i = 0; i < 4 && ok; i++)
            for (int j = 0; j < 4 && ok; j++)
                for (int k = 0; k < 4; k++)
                    if (res[(bc[0][i] << 8) | (bc[1][j] << 4) | bc[2][k]] != 0)
                    {
                        ok = false;
                        break;
                    }
        if (ok)
            exact++;
    }
    return exact;
}

int CountTargetHoles(ReadOnlySpan<int> res)
{
    int holes = 0;
    for (int u = 0; u < 4096; u++)
        if (target4096[u] != 0 && res[u] != 0)
            holes++;
    return holes;
}

void ApplyElementaryShear(ReadOnlySpan<int> src, Span<int> dst, int p, int axis, int i, int j, int scale)
{
    int s = Mod(scale, p);
    for (int idx = 0; idx < src.Length; idx++)
        dst[idx] = Mod(src[idx], p);
    if (s == 0 || i == j)
        return;
    int prevAxis = (axis + 2) % 3;
    for (int t = 0; t < src.Length; t += 48)
    {
        for (int k = 0; k < 4; k++)
        {
            int row = t + 16 * axis + k;
            int col = t + 16 * prevAxis + 4 * k;
            dst[row + 4 * i] = Mod(src[row + 4 * i] + s * src[row + 4 * j], p);
            dst[col + j] = Mod(src[col + j] - s * src[col + i], p);
        }
    }
}

void ApplyTensorProjectionOp(int[] z, int p, int axis, int pivot, int[] normLeg, bool transpose)
{
    int shift = 8 - 4 * axis, shB = 8 - 4 * ((axis + 1) % 3), shC = 8 - 4 * ((axis + 2) % 3);
    for (int b = 0; b < 16; b++)
    {
        int bPart = b << shB;
        for (int c = 0; c < 16; c++)
        {
            int at = bPart | (c << shC);
            int pos = at | (pivot << shift);
            if (!transpose)
            {
                int zp = z[pos];
                if (zp == 0)
                    continue;
                int mul = p - zp;
                for (int k = 0; k < 16; k++)
                    if (normLeg[k] != 0)
                        z[at | (k << shift)] = (z[at | (k << shift)] + mul * normLeg[k]) % p;
            }
            else
            {
                int dot = 0;
                for (int k = 0; k < 16; k++)
                    if (normLeg[k] != 0)
                        dot += z[at | (k << shift)] * normLeg[k];
                z[pos] = Mod(z[pos] - dot, p);
            }
        }
    }
}

(bool Compatible, int DimsRemoved, (int Cell, int Weight)[] Separator) IndependentProjectedTest(
    ReadOnlySpan<int> baseX, int p, ReadOnlySpan<int> residual, ReadOnlySpan<(int Prod, int FixedAxis)> slots)
{
    int n = baseX.Length / 48;
    int[] inv = new int[p];
    for (int v = 1; v < p; v++)
        inv[v] = ModInv(v, p);

    int[] projX = new int[baseX.Length];
    for (int i = 0; i < baseX.Length; i++)
        projX[i] = Mod(baseX[i], p);
    int[] projRes = new int[4096];
    for (int u = 0; u < 4096; u++)
        projRes[u] = Mod(residual[u], p);

    var ops = new List<(int Axis, int Pivot, int[] NormLeg)>();
    ushort[] pivMasks = new ushort[3];

    foreach (var (prod, fixedAxis) in slots)
    {
        int off = 48 * prod + 16 * fixedAxis;
        int pivot = -1;
        for (int c = 0; c < 16; c++)
            if (projX[off + c] != 0)
            {
                pivot = c;
                break;
            }
        if (pivot < 0)
            continue;

        int scale = inv[projX[off + pivot]];
        int[] norm = new int[16];
        for (int c = 0; c < 16; c++)
            norm[c] = projX[off + c] * scale % p;
        ops.Add((fixedAxis, pivot, norm));
        pivMasks[fixedAxis] |= (ushort)(1 << pivot);

        for (int j = 16 * fixedAxis; j < projX.Length; j += 48)
        {
            int pv = projX[j + pivot];
            if (pv == 0)
                continue;
            int mul = p - pv;
            for (int k = 0; k < 16; k++)
                if (norm[k] != 0)
                    projX[j + k] = (projX[j + k] + mul * norm[k]) % p;
        }
        ApplyTensorProjectionOp(projRes, p, fixedAxis, pivot, norm, transpose: false);
    }

    var pivRows = new (int Col, int Val)[]?[4096];
    int[] work = new int[4096];
    for (int t = 0; t < n; t++)
    {
        int bt = 48 * t;
        for (int a = 0; a < 3; a++)
        {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            int shA = 8 - 4 * a, shB = 8 - 4 * b, shC = 8 - 4 * c;
            for (int i = 0; i < 16; i++)
            {
                if (((pivMasks[a] >> i) & 1) != 0)
                    continue;
                Array.Clear(work, 0, 4096);
                int minC = 4096, maxC = -1;
                for (int j = 0; j < 16; j++)
                {
                    int bv = projX[bt + 16 * b + j];
                    if (bv == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        int cv = projX[bt + 16 * c + k];
                        if (cv == 0)
                            continue;
                        int cell = (i << shA) | (j << shB) | (k << shC);
                        work[cell] = (work[cell] + bv * cv) % p;
                        if (cell < minC) minC = cell;
                        if (cell > maxC) maxC = cell;
                    }
                }
                if (minC > maxC)
                    continue;

                for (int cur = minC; cur <= maxC; cur++)
                {
                    int f = work[cur];
                    if (f == 0)
                        continue;
                    if (pivRows[cur] == null)
                    {
                        int s = inv[f];
                        var list = new List<(int Col, int Val)>();
                        for (int col = cur; col <= maxC; col++)
                            if (work[col] != 0)
                                list.Add((col, work[col] * s % p));
                        pivRows[cur] = list.ToArray();
                        break;
                    }
                    int mul = p - f;
                    foreach (var (col, val) in pivRows[cur]!)
                    {
                        work[col] = (work[col] + mul * val) % p;
                        if (col > maxC) maxC = col;
                    }
                }
            }
        }
    }

    Array.Copy(projRes, work, 4096);
    int chosen = -1;
    for (int cur = 0; cur < 4096; cur++)
    {
        int f = work[cur];
        if (f == 0)
            continue;
        if (pivRows[cur] == null)
        {
            chosen = cur;
            break;
        }
        int mul = p - f;
        foreach (var (col, val) in pivRows[cur]!)
            work[col] = (work[col] + mul * val) % p;
    }

    if (chosen < 0)
        return (true, ops.Count, []);

    int[] wProj = new int[4096];
    wProj[chosen] = inv[work[chosen]];
    for (int k = chosen - 1; k >= 0; k--)
    {
        if (pivRows[k] == null)
            continue;
        int dot = 0;
        for (int idx = 1; idx < pivRows[k]!.Length; idx++)
        {
            var (col, val) = pivRows[k]![idx];
            if (col <= chosen && wProj[col] != 0)
                dot = (dot + val * wProj[col]) % p;
        }
        wProj[k] = Mod(-dot, p);
    }

    for (int opIdx = ops.Count - 1; opIdx >= 0; opIdx--)
        ApplyTensorProjectionOp(wProj, p, ops[opIdx].Axis, ops[opIdx].Pivot, ops[opIdx].NormLeg, transpose: true);

    var sep = new List<(int Cell, int Weight)>();
    for (int u = 0; u < 4096; u++)
        if (wProj[u] != 0)
            sep.Add((u, wProj[u]));
    return (false, ops.Count, sep.ToArray());
}

bool VerifyPullbackSeparator(ReadOnlySpan<int> baseX, int p, ReadOnlySpan<int> residual,
    ReadOnlySpan<(int Prod, int FixedAxis)> slots, ReadOnlySpan<(int Cell, int Weight)> sep)
{
    if (sep.Length == 0)
        return false;
    int n = baseX.Length / 48;
    int dot = 0;
    int[] jGrad = new int[baseX.Length];
    int[] bGrad = new int[256 * slots.Length];

    foreach (var (cell, wRaw) in sep)
    {
        int w = Mod(wRaw, p);
        dot = (dot + w * Mod(residual[cell], p)) % p;
        for (int a = 0; a < 3; a++)
        {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            int i = (cell >> (8 - 4 * a)) & 15;
            int j = (cell >> (8 - 4 * b)) & 15;
            int l = (cell >> (8 - 4 * c)) & 15;
            for (int t = 0; t < n; t++)
            {
                int bt = 48 * t;
                int bv = Mod(baseX[bt + 16 * b + j], p);
                int cv = Mod(baseX[bt + 16 * c + l], p);
                if (bv != 0 && cv != 0)
                    jGrad[bt + 16 * a + i] = (jGrad[bt + 16 * a + i] + w * bv * cv) % p;
            }
            for (int s = 0; s < slots.Length; s++)
            {
                if (slots[s].FixedAxis != a)
                    continue;
                int fv = Mod(baseX[48 * slots[s].Prod + 16 * a + i], p);
                if (fv != 0)
                    bGrad[256 * s + 16 * j + l] = (bGrad[256 * s + 16 * j + l] + w * fv) % p;
            }
        }
    }

    if (dot != 1)
        return false;
    foreach (int g in jGrad)
        if (g % p != 0)
            return false;
    foreach (int g in bGrad)
        if (g % p != 0)
            return false;
    return true;
}

int CountContractionNonzeros(ReadOnlySpan<int> baseX, int p, int prod, int fixedAxis, ReadOnlySpan<(int Cell, int Weight)> sep)
{
    int offF = 48 * prod + 16 * fixedAxis;
    int a1 = (fixedAxis + 1) % 3, a2 = (fixedAxis + 2) % 3;
    int shF = 8 - 4 * fixedAxis, sh1 = 8 - 4 * a1, sh2 = 8 - 4 * a2;
    Span<int> mat = stackalloc int[256];
    mat.Clear();
    foreach (var (cell, weight) in sep)
    {
        int fv = Mod(baseX[offF + ((cell >> shF) & 15)], p);
        if (fv == 0)
            continue;
        int idx = (((cell >> sh1) & 15) << 4) | ((cell >> sh2) & 15);
        mat[idx] = (mat[idx] + weight * fv) % p;
    }
    int nnz = 0;
    for (int i = 0; i < 256; i++)
        if (mat[i] != 0)
            nnz++;
    return nnz;
}

// Direct brute-force augmented rank check R_0 in im J(x) + B_S(x) for small rank R synthetic controls.
bool BruteForceAugmentedSolvable(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> r0, ReadOnlySpan<(int Prod, int FixedAxis)> slots)
{
    int n = x.Length / 48;
    int[] inv = new int[p];
    for (int v = 1; v < p; v++)
        inv[v] = ModInv(v, p);

    var pivRows = new (int Col, int Val)[]?[4096];
    int[] colVec = new int[4096];

    void InsertColumn()
    {
        int minC = 4096, maxC = -1;
        for (int u = 0; u < 4096; u++)
            if (colVec[u] != 0)
            {
                if (u < minC) minC = u;
                maxC = u;
            }
        if (minC > maxC)
            return;
        for (int cur = minC; cur <= maxC; cur++)
        {
            int f = colVec[cur];
            if (f == 0)
                continue;
            if (pivRows[cur] == null)
            {
                int s = inv[f];
                var list = new List<(int Col, int Val)>();
                for (int c = cur; c <= maxC; c++)
                    if (colVec[c] != 0)
                        list.Add((c, colVec[c] * s % p));
                pivRows[cur] = list.ToArray();
                return;
            }
            int mul = p - f;
            foreach (var (c, v) in pivRows[cur]!)
            {
                colVec[c] = (colVec[c] + mul * v) % p;
                if (c > maxC) maxC = c;
            }
        }
    }

    for (int t = 0; t < n; t++)
    {
        int bt = 48 * t;
        for (int a = 0; a < 3; a++)
        {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            int shA = 8 - 4 * a, shB = 8 - 4 * b, shC = 8 - 4 * c;
            for (int i = 0; i < 16; i++)
            {
                Array.Clear(colVec, 0, 4096);
                for (int j = 0; j < 16; j++)
                {
                    int bv = Mod(x[bt + 16 * b + j], p);
                    if (bv == 0) continue;
                    for (int k = 0; k < 16; k++)
                    {
                        int cv = Mod(x[bt + 16 * c + k], p);
                        if (cv != 0)
                            colVec[(i << shA) | (j << shB) | (k << shC)] = bv * cv % p;
                    }
                }
                InsertColumn();
            }
        }
    }

    foreach (var (prod, fixedAxis) in slots)
    {
        int off = 48 * prod + 16 * fixedAxis;
        int b = (fixedAxis + 1) % 3, c = (fixedAxis + 2) % 3;
        int shA = 8 - 4 * fixedAxis, shB = 8 - 4 * b, shC = 8 - 4 * c;
        for (int j = 0; j < 16; j++)
            for (int k = 0; k < 16; k++)
            {
                Array.Clear(colVec, 0, 4096);
                for (int i = 0; i < 16; i++)
                {
                    int fv = Mod(x[off + i], p);
                    if (fv != 0)
                        colVec[(i << shA) | (j << shB) | (k << shC)] = fv;
                }
                InsertColumn();
            }
    }

    Array.Copy(r0.ToArray(), colVec, 4096);
    for (int cur = 0; cur < 4096; cur++)
    {
        int f = colVec[cur];
        if (f == 0)
            continue;
        if (pivRows[cur] == null)
            return false;
        int mul = p - f;
        foreach (var (c, v) in pivRows[cur]!)
            colVec[c] = (colVec[c] + mul * v) % p;
    }
    return true;
}

// 1. Direct equivalence check between quotient projection and full 4096 x (48R + 256|S|) augmented system.
var synthRng = new Random(20261229);
int synthTrials = 16, synthPos = 0, synthNeg = 0;
for (int trial = 0; trial < synthTrials; trial++)
{
    int p = trial % 2 == 0 ? 7 : 11;
    int r = 6;
    int[] x = new int[48 * r];
    for (int i = 0; i < x.Length; i++)
        x[i] = synthRng.Next(p);

    int[] r0 = new int[4096];
    (int Prod, int FixedAxis)[] slots = [(0, 0), (1, 2)];
    if (trial % 2 == 0)
    {
        // Construct an exact element of im J(x) + B_S(x).
        int[] y = x.ToArray();
        for (int s = 0; s < slots.Length; s++)
        {
            int a1 = (slots[s].FixedAxis + 1) % 3, a2 = (slots[s].FixedAxis + 2) % 3;
            for (int c = 0; c < 16; c++)
            {
                y[48 * slots[s].Prod + 16 * a1 + c] = (y[48 * slots[s].Prod + 16 * a1 + c] + synthRng.Next(p)) % p;
                y[48 * slots[s].Prod + 16 * a2 + c] = (y[48 * slots[s].Prod + 16 * a2 + c] + synthRng.Next(p)) % p;
            }
        }
        for (int t = 2; t < r; t++)
        {
            int leg = t % 3;
            for (int c = 0; c < 16; c++)
                y[48 * t + 16 * leg + c] = (y[48 * t + 16 * leg + c] + synthRng.Next(p)) % p;
        }
        int[] rx = ComputeResidual(x, p), ry = ComputeResidual(y, p);
        for (int u = 0; u < 4096; u++)
            r0[u] = Mod(rx[u] - ry[u], p);
    }
    else
    {
        for (int k = 0; k < 20; k++)
            r0[synthRng.Next(4096)] = synthRng.Next(1, p);
    }

    bool brute = BruteForceAugmentedSolvable(x, p, r0, slots);
    var proj = IndependentProjectedTest(x, p, r0, slots);
    Check(brute == proj.Compatible, $"Quotient projection disagreed with brute-force augmented solve on trial {trial}.");
    if (proj.Compatible)
        synthPos++;
    else
    {
        synthNeg++;
        Check(VerifyPullbackSeparator(x, p, r0, slots, proj.Separator), $"Pullback separator failed verification on trial {trial}.");
    }
}
Console.WriteLine($"[Theorem 1(1)-(2)] Exact quotient-projection equivalence verified across {synthTrials}/{synthTrials} augmented systems ({synthPos} solvable, {synthNeg} obstructed with verified pullback certificates).");

// 2. Planted multi-product two-leg + full-Jacobian positive controls on exact rational rank 48.
using var doc48 = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
var terms48 = doc48.RootElement.GetProperty("Terms");
Check(terms48.GetArrayLength() == 48, "Expected 48 terms in fixtures/rank48.json.");

int[] LoadRank48Mod(int p)
{
    var arr = new int[48 * 48];
    for (int t = 0; t < 48; t++)
    {
        var term = terms48[t];
        ReadLeg(term.GetProperty("U"), arr.AsSpan(48 * t, 16), p);
        ReadLeg(term.GetProperty("V"), arr.AsSpan(48 * t + 16, 16), p);
        ReadLeg(term.GetProperty("W"), arr.AsSpan(48 * t + 32, 16), p);
    }
    return arr;

    static void ReadLeg(JsonElement leg, Span<int> dst, int modulus)
    {
        int i = 0;
        foreach (var e in leg.EnumerateArray())
        {
            var r = Rational.Parse(e.GetString()!);
            int num = (int)((r.Numerator % modulus + modulus) % modulus);
            int den = (int)((r.Denominator % modulus + modulus) % modulus);
            dst[i++] = num * ModInv(den, modulus) % modulus;
        }
    }
}

int plantedControls = 0;
foreach (int p in new[] { 7, 11, 13 })
{
    int[] exact48 = LoadRank48Mod(p);
    Check(ComputeResidual(exact48, p).All(v => v == 0), $"rank48 mod {p} residual must vanish.");
    for (int kSlots = 1; kSlots <= 4; kSlots++)
    {
        int[] pert = exact48.ToArray();
        var cRng = new Random(9000 + 100 * p + kSlots);
        var planted = new (int Prod, int FixedAxis)[kSlots];
        for (int s = 0; s < kSlots; s++)
        {
            int prod = 3 * s + 1, fixedAx = (s + p) % 3;
            planted[s] = (prod, fixedAx);
            int a1 = (fixedAx + 1) % 3, a2 = (fixedAx + 2) % 3;
            for (int c = 0; c < 16; c++)
            {
                pert[48 * prod + 16 * a1 + c] = (pert[48 * prod + 16 * a1 + c] + cRng.Next(1, p)) % p;
                pert[48 * prod + 16 * a2 + c] = (pert[48 * prod + 16 * a2 + c] + cRng.Next(1, p)) % p;
            }
        }
        for (int h = 20; h < 34; h++)
        {
            int leg = (h + kSlots) % 3;
            for (int c = 0; c < 4; c++)
            {
                int pos = cRng.Next(16);
                pert[48 * h + 16 * leg + pos] = (pert[48 * h + 16 * leg + pos] + cRng.Next(1, p)) % p;
            }
        }

        int[] pertRes = ComputeResidual(pert, p);
        var incomplete = IndependentProjectedTest(pert, p, pertRes, planted.AsSpan(0, kSlots - 1));
        Check(!incomplete.Compatible && VerifyPullbackSeparator(pert, p, pertRes, planted.AsSpan(0, kSlots - 1), incomplete.Separator),
            $"Incomplete {kSlots - 1}/{kSlots} control mod {p} should emit a verified obstruction separator.");

        var complete = IndependentProjectedTest(pert, p, pertRes, planted);
        Check(complete.Compatible, $"Complete {kSlots}/{kSlots} planted control mod {p} failed quotient projection.");
        plantedControls++;
    }
}
Console.WriteLine($"[Theorem 1 Positive/Negative Controls] {plantedControls}/{plantedControls} planted multi-product two-leg + 14-helper perturbations over F_7, F_11, F_13 separated cleanly.");

// 3. Theorem 2: Elementary shear invariance of T_4 = tr(XYZ) and 72-shear audit on rank 48 vs clean_lower40_45.json.
int[] unit64 = new int[48 * 64];
{
    int t = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++, t++)
            {
                unit64[48 * t + 4 * i + j] = 1;
                unit64[48 * t + 16 + 4 * j + k] = 1;
                unit64[48 * t + 32 + 4 * k + i] = 1;
            }
}
Check(ComputeResidual(unit64, 13).All(v => v == 0), "Schoolbook 64-term identity check failed.");
int[] sheared64 = new int[unit64.Length];
for (int axis = 0; axis < 3; axis++)
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
        {
            if (i == j)
                continue;
            for (int scale = 1; scale < 13; scale++)
            {
                ApplyElementaryShear(unit64, sheared64, 13, axis, i, j, scale);
                Check(ComputeResidual(sheared64, 13).All(v => v == 0), $"Elementary shear ({axis},{i},{j},{scale}) failed to preserve T_4.");
            }
        }

foreach (int p in new[] { 7, 11, 13 })
{
    int[] exact48 = LoadRank48Mod(p);
    int[] inv = new int[p];
    for (int v = 1; v < p; v++)
        inv[v] = ModInv(v, p);
    int[] sheared48 = new int[exact48.Length];
    for (int axis = 0; axis < 3; axis++)
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
            {
                if (i == j)
                    continue;
                foreach (int sign in new[] { 1, -1 })
                {
                    ApplyElementaryShear(exact48, sheared48, p, axis, i, j, sign);
                    Check(ComputeResidual(sheared48, p).All(v => v == 0), $"Sheared rank48 mod {p} lost exactness.");
                    for (int b = 0; b < 216; b++)
                        Check(IsBlockClean4Law(sheared48, p, b, inv), $"Exact rank48 mod {p} failed 4-law on shear ({axis},{i},{j},{sign}) block {b}.");
                }
            }
}
Console.WriteLine("[Theorem 2(1)-(2)] Elementary shear invariance of T_4 and 0/72 failing unit shears (0/15,552 sheared blocks) verified on exact rank 48 over F_7, F_11, F_13.");

// 4. Audit all 12 lower-rank clean seeds in fixtures/field/clean_lower40_45.json:
//    - working-frame 0/0/0/0 four-law satisfaction & exact tensor metrics,
//    - linear Jacobian obstruction & unguided 2-slot projected obstruction certificates,
//    - Theorem 1(3) zero-contraction invariance & separator-contraction reselection to full projected compatibility,
//    - 8-shear invariance panel detection of basis-dependent local <2,2,2> failures.
using var cleanDoc = JsonDocument.Parse(File.ReadAllBytes("fixtures/field/clean_lower40_45.json"));
var cleanItems = cleanDoc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray().ToArray();
Check(cleanItems.Length == 12, $"Expected 12 seeds in fixtures/field/clean_lower40_45.json, found {cleanItems.Length}.");

int seedsLinearObstructed = 0, seedsInitialObstructed = 0, seedsUpgradedCompatible = 0, seedsPanelDetected = 0;
int zeroContractionChecks = 0;
bool verifiedR41Upgrade = false, verifiedR44Upgrade = false;

foreach (var item in cleanItems)
{
    int rank = item.GetProperty("Rank").GetInt32();
    int p = item.GetProperty("P").GetInt32();
    string origin = item.GetProperty("Origin").GetString()!;
    int[] factors = item.GetProperty("FeasibleBest").Deserialize<int[]>()!;
    Check(factors.Length == 48 * rank, $"Factor length mismatch on R{rank} F{p} {origin}.");

    int[] inv = new int[p];
    for (int v = 1; v < p; v++)
        inv[v] = ModInv(v, p);

    int[] res = ComputeResidual(factors, p);
    int err = res.Count(v => v != 0);
    int holes = CountTargetHoles(res);
    int exactBlocks = CountExactBlocks(res);
    Check(err > 0, $"Expected positive residual on R{rank} F{p} {origin}.");
    if (rank == 41 && p == 7 && err == 122 && holes == 2 && exactBlocks == 25)
        verifiedR41Upgrade = true;
    if (rank == 44 && p == 7 && err == 75 && holes == 16 && exactBlocks == 10)
        verifiedR44Upgrade = true;

    for (int b = 0; b < 216; b++)
        Check(IsBlockClean4Law(factors, p, b, inv), $"Working-frame 4-law check failed on R{rank} F{p} {origin} block {b}.");

    var linCheck = IndependentProjectedTest(factors, p, res, []);
    Check(!linCheck.Compatible && VerifyPullbackSeparator(factors, p, res, [], linCheck.Separator),
        $"Expected verified linear Jacobian obstruction on R{rank} F{p} {origin}.");
    seedsLinearObstructed++;

    var chosen = new List<(int Prod, int FixedAxis)> { (0, 0), (1, 1) };
    ulong usedMask = 0b11UL;
    var curProj = IndependentProjectedTest(factors, p, res, chosen.ToArray());
    Check(!curProj.Compatible && VerifyPullbackSeparator(factors, p, res, chosen.ToArray(), curProj.Separator),
        $"Expected verified 2-slot projected separator on R{rank} F{p} {origin}.");
    seedsInitialObstructed++;

    // Verify Theorem 1(3): any unused slot (t, f) with zero 16x16 contraction leaves the same separator valid.
    for (int t = 2; t < rank; t++)
        for (int f = 0; f < 3; f++)
            if (CountContractionNonzeros(factors, p, t, f, curProj.Separator) == 0)
            {
                (int Prod, int FixedAxis)[] ext = [chosen[0], chosen[1], (t, f)];
                Check(VerifyPullbackSeparator(factors, p, res, ext, curProj.Separator),
                    $"Zero-contraction slot ({t},{f}) invalidated separator on R{rank} F{p} {origin}.");
                zeroContractionChecks++;
            }

    // Iteratively augment using positive 16x16 separator contraction, prioritizing the mode f
    // with smallest remaining quotient dimension q_f = 16 - dim U_f(S) (maximizing Delta Q_f = Q / q_f).
    int[] axisDims = [1, 1, 0];
    while (!curProj.Compatible && chosen.Count < 16)
    {
        int bestT = -1, bestF = -1, bestScore = -1;
        for (int t = 0; t < rank; t++)
        {
            if (((usedMask >> t) & 1UL) != 0)
                continue;
            for (int f = 0; f < 3; f++)
            {
                int nnz = CountContractionNonzeros(factors, p, t, f, curProj.Separator);
                if (nnz <= 0)
                    continue;
                int score = 1024 * axisDims[f] + nnz;
                if (score > bestScore)
                {
                    bestScore = score;
                    bestT = t;
                    bestF = f;
                }
            }
        }
        Check(bestT >= 0, $"No positive-contraction slot found on R{rank} F{p} {origin}.");
        chosen.Add((bestT, bestF));
        usedMask |= 1UL << bestT;
        int prevDims = curProj.DimsRemoved;
        curProj = IndependentProjectedTest(factors, p, res, chosen.ToArray());
        if (curProj.DimsRemoved > prevDims)
            axisDims[bestF]++;
        if (!curProj.Compatible)
            Check(VerifyPullbackSeparator(factors, p, res, chosen.ToArray(), curProj.Separator),
                $"Intermediate separator failed verification on R{rank} F{p} {origin}.");
    }
    Check(curProj.Compatible, $"Separator-contraction augmentation did not reach compatibility within 16 products on R{rank} F{p} {origin}.");
    Console.WriteLine($"  R{rank} F{p} {origin}: err={err}, holes={holes}, exact={exactBlocks} -> compatible at |S|={chosen.Count} (dims=({axisDims[0]},{axisDims[1]},{axisDims[2]}))");
    seedsUpgradedCompatible++;

    int panelFailures = 0;
    int[] sheared = new int[factors.Length];
    foreach (var (axis, i, j, sign) in shearPanel8)
    {
        ApplyElementaryShear(factors, sheared, p, axis, i, j, sign);
        for (int b = 0; b < 216; b++)
            if (!IsBlockClean4Law(sheared, p, b, inv))
            {
                panelFailures++;
                break;
            }
    }
    if (panelFailures > 0)
        seedsPanelDetected++;
}

Check(seedsLinearObstructed == 12 && seedsInitialObstructed == 12 && seedsUpgradedCompatible == 12 && seedsPanelDetected == 12,
    "Clean seed theorem verification counts did not all reach 12/12.");
Check(verifiedR41Upgrade, "Expected upgraded R41 F7 122-error (2 target holes, 25 exact blocks) clean seed.");
Check(verifiedR44Upgrade, "Expected upgraded R44 F7 75-error (16 target holes, 10 exact blocks) clean seed.");

Console.WriteLine($"[Theorem 1(3) & Reselection] {seedsInitialObstructed}/12 obstructed 2-slot supports upgraded to 12/12 projected-compatible supports ({zeroContractionChecks} zero-contraction invariance checks passed).");
Console.WriteLine($"[Theorem 2(3) Shear Panel] 8-shear panel exposed basis-dependent local <2,2,2> deficits in {seedsPanelDetected}/12 single-frame clean seeds (including upgraded R41=122 and R44=75 seeds).");
Console.WriteLine("All quotient-projected bilinear obstruction and elementary shear invariance checks PASSED.");
