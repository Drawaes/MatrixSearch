using System.Diagnostics;
using System.Reflection;

internal static class BinaryControls
{
    internal static void Run(Assembly assembly)
    {
        var solve = assembly.GetType("BinaryWindow", true)!.GetMethod("Solve",
            BindingFlags.NonPublic | BindingFlags.Static)!;
        int[]? Window(int[] x, int[] target, int[] offsets, bool[] mask, int[] certificate, bool coupled = true)
        {
            bool[]? fixedLow = null;
            if (certificate.Length != 0 && !BinaryReduction.CanChange(x, offsets, mask, out fixedLow))
                throw new InvalidDataException("Eliminated planted support");
            object?[] args = [x, target, offsets, mask, certificate, coupled, 71, Stopwatch.StartNew(), 3000L, null, 1, fixedLow];
            var result = (int[]?)solve.Invoke(null, args);
            if (result == null && args[^3]?.ToString() != "Infeasible")
                throw new InvalidDataException("No conclusive CP-SAT status");
            return result;
        }

        // Two copies of e0^3 cancel over F2. Change them to two copies of
        // e1^3. The old Jacobian is identically zero in cell (1,1,1).
        // Six unrelated unit products fill the rest of the eight-term window.
        var x = new int[9 * 48];
        for (int t = 0; t < 9; t++)
        {
            int k = t < 2 ? 0 : t == 8 ? 2 : t + 2;
            for (int leg = 0; leg < 3; leg++) x[t * 48 + leg * 16 + k] = 1;
        }
        var planted = (int[])x.Clone();
        for (int i = 0; i < 96; i += 16)
        {
            planted[i] = 0;
            planted[i + 1] = 1;
        }
        // Cell (3,2,2) forces the ninth product's otherwise zero A3 to 2.
        // No editable term can contribute here, even via its high bits.
        int outside = 48 * 8 + 3;
        planted[outside] = 2;
        int[] target = Tensor(planted);
        var proof = BinaryLift.Analyze(x, target);
        Snapshot.CheckCertificate(x, target, proof.Certificate);
        int[] offsets = Enumerable.Range(0, 8).Select(i => 48 * i).ToArray();
        bool[] mask = x.Zip(planted, (a, b) => a != 0 || (b & 1) != 0).ToArray();
        int[] y = Window(x, target, offsets, mask, proof.Certificate) ?? throw new InvalidDataException("Lost planted lift");
        if (!Tensor(y).SequenceEqual(target) || y[outside] != 2 || y.Any(v => (uint)v > 3)
            || !y.AsSpan(384).ToArray().Select(v => v & 1).SequenceEqual(x.Skip(384)))
            throw new InvalidDataException("Invalid outside lift");
        int changed = x.Chunk(48).Zip(y.Chunk(48)).Count(pair =>
            pair.First.Zip(pair.Second).Any(c => c.First != (c.Second & 1)));
        if (changed < 2) throw new InvalidDataException("Uncoordinated witness");
        Console.WriteLine($"Mod-4 coordinated witness replayed, changed terms={changed}, outside A3={y[outside]}");

        // Permit an unrelated cancelling pair edit but keep all factors zero
        // at the obstruction. Only the projected certificate rules this out.
        bool[] unrelated = Array.ConvertAll(x, v => v != 0);
        for (int i = 0; i < 96; i += 16) unrelated[i + 10] = true;
        if (Window(x, target, offsets, unrelated, proof.Certificate, false) != null)
            throw new InvalidDataException("Projected contradiction ignored");
        Console.WriteLine("Projected certificate rejected unrelated support changes");

        // A second, unreachable high bit leaves every mod-2 constraint intact.
        // (3,3,2) cannot receive contributions from two high factors modulo four.
        target[3 * 256 + 3 * 16 + 2] = 2;
        var low = Window(x, target, offsets, mask, proof.Certificate, false);
        if (low == null || Tensor(low).Zip(target).Any(v => ((v.First ^ v.Second) & 1) != 0)
            || Window(x, target, offsets, mask, proof.Certificate) != null)
            throw new InvalidDataException("Window failed to distinguish mod 2 from mod 4");
        Console.WriteLine("Mod-2 feasible, mod-4 incompatible outside correction rejected");

        // Force negative frozen residuals, carry propagation and nonzero high bits
        // outside the low mask. All nine products contribute in the same cell.
        Array.Clear(x);
        for (int i = 0; i < x.Length; i += 16) x[i] = 1;
        planted = (int[])x.Clone();
        planted[0] = 3;
        planted[33] = 2;
        target = Tensor(planted);
        y = Window(x, target, [0, 48, 96, 144], x.Select(v => v != 0).ToArray(), [])
            ?? throw new InvalidDataException("Lost carry witness");
        if (!Tensor(y).SequenceEqual(target)) throw new InvalidDataException("Carry mismatch");
        Console.WriteLine("Mod-4 carry and negative frozen residual replayed");
    }

    private static int[] Tensor(int[] x)
    {
        int[] values = new int[4096];
        for (int t = 0; t < x.Length; t += 48)
        for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++)
        for (int k = 0; k < 16; k++)
            values[256 * i + 16 * j + k] += x[t + i] * x[t + 16 + j] * x[t + 32 + k];
        return Array.ConvertAll(values, v => v & 3);
    }
}
