using static System.Math;

static partial class Audit
{
    static void Controls()
    {
        double[] grid = [2, 1.5, 1, .75, .5, .25, .125];
        foreach (string name in new[] { "finite", "finiteOnly", "triple", "second", "broken", "magnified" })
        {
            int p = name switch { "finite" or "finiteOnly" => 0, "second" => 2, _ => 1 };
            double[] target = new double[4096];
            if (name == "second")
                target[272] = target[257] = target[17] = 2;
            else if (name is "finite" or "finiteOnly")
                target[0] = target[256] = target[512] = 1;
            else
                target[16] = target[1] = target[288] = target[258] = 1;

            Frame Sample(double t)
            {
                var f = new double[144];
                for (int j = 0; j < 3; j++)
                {
                    int s = 48 * j;
                    f[s + 16] = f[s + 32] = 1;
                    if (name is "finite" or "finiteOnly")
                    {
                        f[s + j] = 1;
                        f[s + 17] = (name == "finite" ? t : (t - 1) / 4) * (j + 1);
                    }
                    else if (name == "second")
                    {
                        // Forward second difference of (e0 + u e1)^3.
                        f[s] = (j == 1 ? -2 : 1) / (t * t);
                        f[s + 1] = f[s] * j * t;
                        f[s + 17] = f[s + 33] = j * t;
                    }
                    else
                    {
                        // Three distinct residues, no opposite pair.
                        if (j < 2)
                        {
                            f[s + j] = 1 / t;
                            f[s + 17 + j] = f[s + 33 + j] = name == "magnified" ? 1 : t;
                        }
                        else
                        {
                            f[s] = f[s + 1] = -1 / t;
                            if (name == "broken")
                                f[s + 2] = (1 / t - 1) / 16;
                        }
                    }
                    // Change signed reciprocal leg scales independently.
                    double g = (j == 1 ? -1 : 1) * (t + 1);

                    for (int i = 0; i < 16; i++)
                    {
                        f[s + 16 + i] *= g;
                        f[s + i] /= g;
                    }
                }
                double expected = name switch
                {
                    "finite" => t * Sqrt(14),
                    "finiteOnly" => Abs(t - 1) * Sqrt(14) / 4,
                    "second" => 6 * t,
                    "broken" => Sqrt(2 * t * t + Pow((1 / t - 1) / 16, 2)),
                    "magnified" => Sqrt(4 * Pow(1 / t - 1, 2) + 2 / (t * t)),
                    _ => Sqrt(2) * t
                };
                Check(Abs(Error(Evaluate(f), target) - expected) < 1e-12, "control formula");
                return new("sample", new(3, 0, expected * expected, f, new(new("plant", 0))));
            }
            var samples = grid.Select(Sample).ToArray();
            var raw = Fit(samples[..^1], grid[..^1], p, Max(1, p), false, true);
            Check(StackError(raw.At(grid[^1]), samples[^1]) < 1e-11, "control holdout");
            var recovered = new Arc(p, raw.Coeff.Select(row => row.Select(v =>
            {
                double n = Round(16 * v) / 16;
                Check(Abs(n - v) < 1e-11, "control reconstruction");
                return n;
            }).ToArray()).ToArray());
            foreach (double t in grid.Append(.0625))
                Check(StackError(recovered.At(t), Sample(t)) < 1e-12, "control refit");
            bool pass = Measure(name, "planted", recovered, target, samples[^1], grid[^1], "", null);
            Check(pass == (name is "finite" or "triple" or "second"), "control decision");
        }
        var f = new double[192];
        for (int i = 0; i < 4; i++)
        {
            int s = i * 48;
            f[s + i % 2] = i < 2 ? 1 : -1;
            f[s + 16] = 1;
            f[s + 32] = f[s + 33] = f[s + 34] = .5;
            f[s + 35] = i < 2 ? .5 : -.5;
        }
        var plant = new Frame("group4", new(4, 0, 0, f, new(new("plant", 0))));
        var expectedGroup = new double[4096];
        expectedGroup[3] = expectedGroup[259] = 1;
        var (cluster, groups) = Cluster(plant, .49, true);
        Check(groups.Length > 0, "control grouping");
        Check(Measure("group4", "group", cluster, expectedGroup, plant, 1, groups, null), "cluster control");
    }
}
