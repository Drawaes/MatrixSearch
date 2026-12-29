using System.IO.Compression;

// Coefficients are term-major, then A_ij, B_jk, C_ki. Modulus 0 means integer equality.
sealed class Template(string name, int modulus, int[] target, int[] start, bool[] mask, bool flexible)
{
    public string Name => name;
    public int P => modulus;
    public int[] Target => target;
    public int[] Start => start;
    public bool[] Mask => mask;
    public bool Optional => flexible;
    public int[][] Legs { get; } = Enumerable.Range(0, start.Length / 16)
        .Select(i => Enumerable.Range(16 * i, 16).Where(j => mask[j]).ToArray()).ToArray();

    public bool Wrong(int d) => modulus == 0 ? d != 0 : d % modulus != 0;

    public record struct Triple(int A, int B, int C);
    public List<Triple>[] Cells()
    {
        List<Triple>[] rows = Enumerable.Range(0, 4096).Select(_ => new List<Triple>()).ToArray();
        for (int t = 0; t < Legs.Length; t += 3)
            foreach (int a in Legs[t])
                foreach (int b in Legs[t + 1])
                    foreach (int c in Legs[t + 2])
                        rows[(a % 16 * 16 + b % 16) * 16 + c % 16].Add(new(a, b, c));
        return rows;
    }

    // Independent dense evaluation, without consulting the encoded products, objective or cell builder.
    public int Verify(int[] x, bool checkDomain = true)
    {
        if (x.Length != start.Length || x.Length % 48 != 0)
            throw new InvalidDataException();
        for (int i = 0; i < x.Length; ++i)
        {
            if (x[i] > 1 || x[i] < (modulus == 2 ? 0 : -1))
                throw new InvalidDataException("Alphabet");
            if (!checkDomain)
                continue;
            if (!mask[i] && x[i] != 0 || !flexible && mask[i] && x[i] == 0)
                throw new InvalidDataException("Support");
            if (i % 16 == 0 && !x.AsSpan(i, 16).ContainsAnyExcept(0))
                throw new InvalidDataException("Empty leg");
        }
        int errors = 0;
        for (int u = 0; u < 4096; ++u)
        {
            int total = 0;
            for (int j = 0; j < x.Length; j += 48)
                total += x[j + (u >> 8)] * x[j + 16 + ((u >> 4) & 15)] * x[j + 32 + (u & 15)];
            int d = total - target[u];
            if ((modulus == 0 ? d : d % modulus) != 0)
                errors++;
        }
        return errors;
    }
}

static class Instances
{
    static int[] Tensor(bool restricted)
    {
        int[] target = new int[4096];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                {
                    int a = 4 * i + j;
                    if (restricted && a is 0 or 15)
                        continue;
                    target[256 * a + 16 * (4 * j + k) + 4 * k + i] = 1;
                }
        return target;
    }

    static int[] Binary()
    {
        using var zip = ZipFile.OpenRead("upstream/schemes/schemes/known/alpha_tensor/factorizations_f2.npz");
        using var r = new BinaryReader(zip.GetEntry("4,4,4.npy")!.Open());
        if (r.ReadBytes(8)[6] != 1)
            throw new InvalidDataException();
        string header = System.Text.Encoding.ASCII.GetString(r.ReadBytes(r.ReadUInt16()));
        if (!header.Contains("(3, 16, 47)") || !header.Contains("'<i8'") || !header.Contains("False"))
            throw new InvalidDataException(header);
        int[] x = new int[47 * 48];
        for (int j = 0; j < 48; j++)
            for (int t = 0; t < 47; t++)
                x[48 * t + j] = (int)(r.ReadInt64() & 1);
        return x;
    }

    // Strassen, with the output transposed for trace(ABC). Remove A_00 and A_33 after tensoring.
    static int[] Restricted()
    {
        string[][] s = [
            ["+00+", "+00+", "+00+"], ["00++", "+000", "0+0-"],
            ["+000", "0+0-", "00++"], ["000+", "-0+0", "++00"],
            ["++00", "000+", "-0+0"], ["-0+0", "++00", "000+"],
            ["0+0-", "00++", "+000"]
        ];
        int V(char c) => c == '+' ? 1 : c == '-' ? -1 : 0;
        List<int> result = [];
        foreach (var outer in s)
            foreach (var inner in s)
            {
                int[] term = new int[48];
                for (int leg = 0; leg < 3; leg++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            term[16 * leg + i * 4 + j] = V(outer[leg][2 * (i / 2) + j / 2]) * V(inner[leg][2 * (i % 2) + j % 2]);
                term[0] = term[15] = 0;
                if (term.AsSpan(0, 16).ContainsAnyExcept(0))
                    result.AddRange(term);
            }
        if (result.Count != 47 * 48)
            throw new InvalidDataException();
        return result.ToArray();
    }

    static bool[] Expand(int[] x, int extra, int seed)
    {
        var random = new Random(seed);
        var mask = x.Select(v => v != 0).ToArray();
        for (int i = 0; i < x.Length; i += 16)
        {
            var zeros = Enumerable.Range(i, 16).Where(j => !mask[j]).ToArray();
            random.Shuffle(zeros);
            foreach (int j in zeros.Take(extra))
                mask[j] = true;
        }
        return mask;
    }

    // Give each currently wrong cell several routes to a new product by adding missing slots.
    static void Patch(bool[] mask, int[] x, int p, int width)
    {
        int[] target = Tensor(false);
        var temp = new Template("", p, target, x, mask, true);
        var rows = temp.Cells();
        for (int u = 0; u < rows.Length; u++)
        {
            if (!temp.Wrong(rows[u].Sum(t => x[t.A] * x[t.B] * x[t.C]) - target[u]))
                continue;
            var choices = Enumerable.Range(0, x.Length / 48)
                .Select(t => new[] { 48 * t + u / 256, 48 * t + 16 + u / 16 % 16, 48 * t + 32 + u % 16 })
                .Where(idx => idx.Any(i => x[i] == 0)).OrderBy(idx => idx.Count(i => x[i] == 0));
            foreach (var idx in choices.Take(width))
                foreach (var i in idx)
                    mask[i] = true;
        }
    }

    static int[] Drop(int[] x, int n)
    {
        var terms = x.Chunk(48).ToArray();
        int omit = Enumerable.Range(0, terms.Length)
            .OrderBy(t => terms[t].Chunk(16).Aggregate(1, (v, leg) => v * leg.Count(a => a != 0))).ElementAt(n);
        return terms.Where((_, t) => t != omit).SelectMany(t => t).ToArray();
    }

    public static IEnumerable<Template> Residual(string name, string file, int errors)
    {
        var x = File.ReadAllText("tools/Discovery/Sat/" + file).Trim()
            .Select(c => c == '2' ? -1 : c - '0').ToArray();
        if (x.Length != 2256 || Audit.Check(name, x, 3) != errors)
            throw new InvalidDataException("Fixture");
        var full = Tensor(false);
        yield return new(name + "-sign", 3, full, x, Expand(x, 0, 0), false);
        foreach (int n in new[] { 2, 8, 47 })
        {
            var mask = Expand(x, 0, 0);
            Patch(mask, x, 3, n);
            yield return new($"{name}-patch-{n}", 3, full, x, mask, true);
        }
    }

    public static IEnumerable<Template> All()
    {
        var b = Binary();
        var s = Restricted();
        var full = Tensor(false);
        var restricted = Tensor(true);
        var cuts = File.ReadLines("src/RankCutStarts.txt")
            .Select(line => line.Select(c => c == '2' ? -1 : c - '0').ToArray()).ToArray();
        var corrupted = (int[])restricted.Clone();
        corrupted[256 + 64] = -1;
        foreach (int p in new[] { 3, 0 })
        {
            string field = p == 3 ? "f3" : "z";
            var positive = new Template($"{field}-restricted", p, restricted, s, Expand(s, 0, 0), false);
            if (positive.Verify(s) != 0)
                throw new InvalidDataException("Strassen control");
            yield return positive;
            yield return new($"{field}-corrupt", p, corrupted, s, Expand(s, 0, 0), false);
        }
        if (new Template("", 2, full, b, Expand(b, 0, 0), true).Verify(b) != 0 ||
            new Template("", 3, full, cuts[0], Expand(cuts[0], 0, 0), false).Verify(cuts[0]) != 23)
            throw new InvalidDataException("Reference data");
        foreach (int extra in new[] { 1, 2, 4 })
            yield return new($"f2-planted-{extra}", 2, full, b, Expand(b, extra, 2026), true);
        foreach (int extra in new[] { 1, 2, 3 })
        {
            // Forbid one high-incidence planted slot, then expose independent replacements.
            var x = (int[])b.Clone();
            int erase = Enumerable.Range(0, x.Length)
                .Where(i => x[i] != 0 && x.AsSpan(i / 16 * 16, 16).Count(1) > 1)
                .OrderByDescending(i => x.AsSpan(i / 48 * 48, 48).Count(1)).ElementAt(extra - 1);
            x[erase] = 0;
            var mask = Expand(x, extra, 717);
            Patch(mask, x, 2, 5);
            mask[erase] = false;
            yield return new($"f2-ban-{extra}", 2, full, x, mask, true);
        }
        yield return new("f3-planted-flex", 3, restricted, s, Expand(s, 1, 441), true);
        yield return new("z-planted-flex", 0, restricted, s, Expand(s, 1, 441), true);
        yield return new("z-binary-sign", 0, full, b, Expand(b, 0, 0), false);
        yield return new("f3-binary-sign", 3, full, b, Expand(b, 0, 0), false);
        foreach (int extra in new[] { 0, 2, 4 })
        {
            var x = Drop(b, extra);
            var mask = Expand(x, extra, 814);
            Patch(mask, x, 2, 6);
            yield return new($"f2-r46-{extra}", 2, full, x, mask, true);
        }
        foreach (int i in Enumerable.Range(0, cuts.Length))
        {
            var x = cuts[i];
            yield return new($"f3-sign-{i}", 3, full, x, Expand(x, 0, 0), false);
            var mask = Expand(x, 0, 0);
            Patch(mask, x, 3, 4);
            yield return new($"f3-flex-{i}", 3, full, x, mask, true);
            if (i >= 3)
                continue;
            var y = Drop(x, i);
            var wide = Expand(y, 1, 165 + i);
            Patch(wide, y, 3, 6);
            yield return new($"f3-r46-{i}", 3, full, y, wide, true);
            var z = Expand(b, i, 867);
            Patch(z, b, 0, 2);
            yield return new($"z-flex-{i}", 0, full, b, z, true);
        }
    }
}


