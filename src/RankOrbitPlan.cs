using System.Text.Json;

internal static partial class RankGpu
{
    // The seed in sixteenths predates basis minimisation. The array of
    // permutations is in results/neon-review-20261215/partitions.json order.
    internal sealed record OrbitMap(int[][] Parameters, int[][] Orbits);
    internal sealed record OrbitLibrary(int[] Sixteenths, OrbitMap[] Maps);
    private static readonly Lazy<OrbitPlan[]> OrbitPlans = new(BuildOrbitPlans);

    private sealed record OrbitPlan(int Id, int Order, int[] Action, double[] Seed, int Groups)
    {
        internal int Size => Seed.Length / Width;
        internal int Target => Size - Order;
        internal int Singletons => Size - Groups * Order;
        internal string Name => Id == 0 ? "49-cyclic" : Id == 1 ? "49-reversal" : $"48-pairs-{Id - 2:D2}";

        // Act on one factor triple, using signed one-based positions.
        internal int[] Move(int[] f, int prime)
        {
            var g = new int[Width];
            for (int i = 0; i < Width; i++)
                g[i] = Mod(Math.Sign(Action[i]) * f[Math.Abs(Action[i]) - 1], prime);
            return g;
        }

        internal double[] Delete(int group)
        {
            int start = group * Order * Width;
            return [.. Seed.AsSpan(0, start), .. Seed.AsSpan(start + Order * Width)];
        }

        internal int[] Projection(int rank)
        {
            int[] map = Enumerable.Range(1, rank * Width).ToArray();
            if (Order == 3)
                return map; // The CUDA cyclic projection averages triples.
            int end = (rank - Singletons) * Width;
            for (int start = 0; start < end; start += 2 * Width)
                for (int j = 0; j < Width; j++)
                {
                    int a = start + Math.Abs(Action[j]) - 1, b = start + Width + j;
                    map[a] = Math.Sign(Action[j]) * (b + 1);
                    map[b] = Math.Sign(Action[j]) * (a + 1);
                }
            for (int t = end; t < map.Length; t += Width)
                for (int j = 0; j < Width; j++)
                    map[t + j] = Math.Sign(Action[j]) * (t + Math.Abs(Action[j]));
            return map;
        }

        internal void Project(double[] f, int[] map)
        {
            if (Order == 2)
            {
                for (int i = 0; i < map.Length; i++)
                {
                    int j = Math.Abs(map[i]) - 1;
                    if (j < i)
                        continue;
                    int sign = Math.Sign(map[i]);
                    f[i] = (f[i] + sign * f[j]) * .5;
                    f[j] = sign * f[i];
                }
                return;
            }
            int stop = f.Length - Width * Singletons;
            for (int t = 0; t < stop; t += 3 * Width)
                for (int j = 0; j < Width; j++)
                {
                    int a = t + j, b = t + Width + (j + 32) % 48, c = t + 2 * Width + (j + 16) % 48;
                    f[a] = f[b] = f[c] = (f[a] + f[b] + f[c]) / 3;
                }
            for (int term = stop; term < f.Length; term += Width)
                for (int a = term; a < term + 16; a++)
                    f[a] = f[a + 16] = f[a + 32] = (f[a] + f[a + 16] + f[a + 32]) / 3;
        }
    }

    private static OrbitPlan[] BuildOrbitPlans()
    {
        using var stream = SolverTables.Embedded("RankOrbitSeeds.json");
        var lib = JsonSerializer.Deserialize<OrbitLibrary>(stream)!;
        var original = Array.ConvertAll(lib.Sixteenths, v => v / 16.0);
        if (lib.Maps.Length != 19 || original.Length != 48 * Width || Loss(original) != 0)
            throw new InvalidDataException("Invalid symmetry library");
        List<OrbitPlan> plans = [];
        foreach (var entry in lib.Maps)
        {
            int id = plans.Count, order = id == 0 ? 3 : 2;
            double[] source = id < 2 ? RecursiveSeed : original;
            var g = entry.Parameters;
            var action = new int[Width];
            for (int j = 0; j < Width; j++)
            {
                if (order == 3)
                    action[j] = (j + 16) % Width + 1;
                else
                {
                    int l = j / 16, a = g[l][j / 4 % 4], b = g[(l + 1) % 3][j % 4];
                    action[j] = Math.Sign(a * b) * (l * 16 + 4 * (Math.Abs(a) - 1) + Math.Abs(b));
                }
            }
            if (!entry.Orbits.SelectMany(o => o).Order().SequenceEqual(Enumerable.Range(0, source.Length / Width)) ||
               !action.Select(x => Math.Abs(x)).Order().SequenceEqual(Enumerable.Range(1, Width)))
                throw new InvalidDataException("Bad symmetry partition");
            // Choose gauges by propagating the first term along each orbit.
            List<double> values = [];
            foreach (var orbit in entry.Orbits.OrderByDescending(x => x.Length))
            {
                double[] current = source.AsSpan(orbit[0] * Width, Width).ToArray();
                foreach (int index in orbit)
                {
                    // Compare the entire rank-one tensor, including its scale.
                    for (int a = 0; a < 16; a++)
                        for (int b = 16; b < 32; b++)
                            for (int c = 32; c < 48; c++)
                            {
                                int t = index * Width;
                                if (current[a] * current[b] * current[c] != source[t + a] * source[t + b] * source[t + c])
                                    throw new InvalidDataException("Mismatched orbit term");
                            }
                    values.AddRange(current);
                    current = Array.ConvertAll(action, i => Math.Sign(i) * current[Math.Abs(i) - 1]);
                }
            }
            var plan = new OrbitPlan(id, order, action, values.ToArray(), entry.Orbits.Count(o => o.Length == order));
            var copy = (double[])plan.Seed.Clone();
            plan.Project(copy, plan.Projection(plan.Size));
            if (plan.Singletons != (id < 2 ? 1 : 0) || !copy.SequenceEqual(plan.Seed) || Loss(copy) != 0)
                throw new InvalidDataException("Invalid projected orbit seed");
            plans.Add(plan);
        }
        return plans.ToArray();
    }
}
