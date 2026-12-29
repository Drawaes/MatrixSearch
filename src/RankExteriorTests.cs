internal static partial class RankGpu
{
    // A separate CPU assembly from the full tensor checks indexing and signs.
    private static int CpuExterior(int[] tensor, int k)
    {
        int[] m = new int[48 * 48];
        for (int leg = 0; leg < 3; leg++)
        {
            Array.Clear(m);
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int l = 0; l < 3; l++)
                    {
                        long sum = 0;
                        for (int c = 0; c < 16; c++)
                            sum += (long)GroupProjection[leg * 48 + l * 16 + c] * tensor[SliceIndex(leg, c, i, j)];
                        int a = 16 * ((l + 1) % 3), b = 16 * ((l + 2) % 3);
                        m[(a + i) * 48 + b + j] = (int)(sum % Prime);
                        m[(b + i) * 48 + a + j] = (int)(-sum % Prime);
                    }
            if (FieldMatrixRank(m, 48, 48) > 2 * k)
                return 4 + leg;
        }
        return 0;
    }

    private static void TestExterior(int[] f, int d, int[] control, Random rng)
    {
        int[] r = GridResidual(f, d);
        var slices = ProjectExterior(f, r);
        var controlSlices = ProjectExterior(control, new int[4096]);
        int[] matrix = new int[48 * 48];
        int tests = 0, eliminated = 0;
        foreach (int k in Enumerable.Range(7, 17))
        {
            int[] groups = GuidedRange(f, r, k, 32, rng);
            int[] result = new int[groups.Length / k];
            ScreenExterior(f, r, groups, k, result);
            for (int i = 0; i < result.Length; i++)
            {
                int[] terms = groups.AsSpan(i * k, k).ToArray();
                if (ProjectedWitness(slices, f.Length / Width, terms, k, matrix) != result[i] ||
                    ProjectedWitness(controlSlices, control.Length / Width, terms, k, matrix) != 0)
                    throw new InvalidOperationException("Cached projection mismatch");
                if (terms.Distinct().Count() != k || result[i] != CpuExterior(LocalTensor(f, r, terms), k))
                    throw new InvalidOperationException($"Exterior filter mismatch size {k}");
                if (result[i] != 0)
                    eliminated++;
                tests++;
            }
            Array.Clear(result);
            ScreenExterior(control, new int[4096], groups, k, result);
            if (result.Any(x => x != 0))
                throw new InvalidOperationException("Rejected an exact exterior control");
            var end = GroupChunk(47, k, ChooseCount(47, k) - 1);
            if (end.Count != 1 || end.Offset >= ChooseCount(47, k))
                throw new InvalidOperationException("Bad terminal chunk");
        }
        if (eliminated == 0)
            throw new InvalidOperationException("Empty exterior coverage");
        // Supplying a fiber that spans two nonzero coordinates still needs only one dimension.
        int[] simple = new int[4096];
        simple[0] = 64;
        simple[256] = 128;
        var q = Enumerable.Range(0, 3).Select(l => FiberBasis(simple, l)).ToArray();
        float[] small = CompressTarget(simple, 4, q);
        if (small.Length != 1 || Math.Abs(small[0] * q[0][0][1] - 2) > 1e-5 ||
            InvariantScore(simple) != InvariantScore(Formulas.Target(4).Select((_, i) => i == 0 ? 64 : 0).ToArray()))
            throw new InvalidOperationException("Incorrect subspace or invariant score");
        int[] slots = Enumerable.Range(0, 12).ToArray();
        var basis = Enumerable.Range(0, 3).Select(l => FiberBasis(LocalTensor(f, r, slots), l)).ToArray();
        var starts = LocalStarts(f, d, slots, basis, 2048, rng);
        HashSet<string> keys = [];
        for (int lane = 0; lane < 2048; lane++)
        {
            if (!keys.Add(Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(starts.AsSpan(lane * 12 * Width, 12 * Width)))))
                throw new InvalidOperationException("Repeated start");
        }
        Console.WriteLine($"Checked {tests} CPU/CUDA exterior decisions and {tests} positive controls, sizes 7-23.");
    }
}
