internal static partial class RankGpu
{
    // Target missing monomials by filling their absent factors in a single product.
    // Compare with random edits at the same cost on the same CUDA schedule.
    private static void SeedCoverage(byte[] source, byte[] starts, int p, int[] wrong, int[] missing, Random rng)
    {
        source.CopyTo(starts, 0);
        source.CopyTo(starts, 2256);
        for (int i = 2; i < starts.Length / 2256; i += 2)
        {
            var control = starts.AsSpan(i * 2256, 2256);
            var trial = starts.AsSpan((i + 1) * 2256, 2256);
            source.CopyTo(control);
            source.CopyTo(trial);
            int changes = 0;
            for (int step = 0; step <= i / 2 % 4; step++)
            {
                int cell = missing[rng.Next(missing.Length)], term = 48 * rng.Next(47);
                for (int axis = 0; axis < 3; axis++)
                {
                    int leg = term + axis * 16;
                    int pos = leg + ((cell >> (8 - 4 * axis)) & 15);
                    if (trial[pos] != 0)
                        continue;
                    int donor = rng.Next(16);
                    for (int j = 0; j < 16 && trial[leg + donor] == 0; j++)
                        donor = (donor + 1) % 16;
                    if (trial[leg + donor] == 0)
                        continue;
                    trial[pos] = trial[leg + donor];
                    changes++;
                }
            }
            for (int j = 0; j < changes; j++)
            {
                int leg = rng.Next(141);
                int key = j % 3 == 2 ? rng.Next(16) : (wrong[rng.Next(wrong.Length)] >> (8 - 4 * (leg % 3))) & 15;
                int h = leg * 16 + key;
                control[h] = (byte)((control[h] + rng.Next(1, p)) % p);
            }
        }
    }

    private static void TestCoverageSeeds()
    {
        var source = new byte[2256];
        for (int i = 1; i < source.Length; i += 16)
            source[i] = 1;
        foreach (int p in new[] { 3, 5 })
        {
            var starts = new byte[2256 * 64];
            SeedCoverage(source, starts, p, [0], [0], new Random(322));
            if (!source.SequenceEqual(starts.Take(2256)) || !source.SequenceEqual(starts.Skip(2256).Take(2256)))
                throw new Exception("Coverage unmodified control");
            for (int i = 3; i < 64; i += 2)
            {
                int count = 0;
                for (int h = 0; h < 2256; h += 48)
                {
                    int off = i * 2256 + h;
                    if (starts[off] * starts[off + 16] * starts[off + 32] != 0)
                        count++;
                    if (starts[off + 1] != 1 || starts[off + 17] != 1 || starts[off + 33] != 1)
                        throw new Exception("Coverage donor changed");
                }
                if (count == 0 || count > 4)
                    throw new Exception("Coverage product count");
            }
        }
    }
}
