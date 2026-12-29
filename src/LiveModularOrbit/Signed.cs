using System.Text.Json;

internal static unsafe partial class RankGpu
{
    internal sealed partial class LiveModularOrbit
    {
        // Signed one-based coordinate permutations, as in RankOrbitPlan.
        private static int[] Action(int[][] g) => Enumerable.Range(0, 48).Select(j =>
        {
            int a = j / 16, i = g[a][j / 4 % 4], k = g[(a + 1) % 3][j % 4];
            return Math.Sign(i * k) * (16 * a + 4 * (Math.Abs(i) - 1) + Math.Abs(k));
        }).ToArray();

        private static int[] ComposeActions(int[] a, int[] b) =>
            Array.ConvertAll(b, i => Math.Sign(i) * a[Math.Abs(i) - 1]);

        private static int[][][] Vertices(string name, OrbitLibrary library)
        {
            int count = name switch { "H2" => 1, "H4" => 2, "H8" => 3, "H16" => 4, _ => throw new ArgumentException(name) };
            List<int[][]> group = [[[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]]];
            foreach (int id in new[] { 17, 18, 16, 2 }.Take(count))
            {
                var next = library.Maps[id].Parameters;
                group.AddRange(group.Select(h => next.Zip(h, ComposeActions).ToArray()).ToArray());
            }
            return [.. group];
        }

        private static Sector Stabilized(List<int[]> group, int fixedBy, int mask)
        {
            // Multiplying a lift by two whole-leg signs leaves the action
            // on simple tensors unchanged. Use the projective left cosets.
            static string Key(int[] g)
            {
                int a = Math.Sign(g[0]), b = Math.Sign(g[16]);
                return string.Join(",", g.Select((x, i) => x * (i < 16 ? a : i < 32 ? b : a * b)));
            }
            var ids = group.Select((g, i) => (key: Key(g), i)).ToDictionary(t => t.key, t => t.i);
            int[] reps = Enumerable.Range(0, group.Count)
                .Where(i => i < ids[Key(ComposeActions(group[i], group[fixedBy]))]).ToArray();
            if (reps.Length * 2 != group.Count) throw new InvalidDataException("Invalid signed cosets");
            var signs = Enumerable.Repeat(-1, group.Count).ToArray();
            signs[0] = 0;
            signs[fixedBy] = mask;
            return new(reps, signs);
        }

        internal static Field SignedField(string name, int p, OrbitLibrary library)
        {
            if (name is "SkewS3" or "Cycle") return new Field(name, p);
            List<int[]> group = [Enumerable.Range(1, 48).ToArray()];
            if (name == "A4")
            {
                // Four double transpositions including the identity, followed
                // by the other two cosets of this normal subgroup.
                foreach (int i in Enumerable.Range(1, 3))
                {
                    var v = Enumerable.Range(0, 4).Select(j => (i ^ j) + 1).ToArray();
                    group.Add(Action([v, v, v]));
                }
                int[] c = [2, 3, 1, 4];
                var cycle = Action([c, c, c]);
                foreach (int[] g in new[] { cycle, ComposeActions(cycle, cycle) })
                    group.AddRange(group.Take(4).Select(b => ComposeActions(g, b)).ToArray());
            }
            else
            {
                group = Vertices(name, library).Select(Action).ToList();
            }
            int n = group.Count;
            var free = new Sector(Enumerable.Range(0, n).ToArray(),
                Enumerable.Range(0, n).Select(i => i == 0 ? 0 : -1).ToArray());
            Sector[] types = name == "A4"
                ? [free, new([0, 4, 8], Enumerable.Range(0, n).Select(i => i < 4 ? 0 : -1).ToArray())]
                : [free];
            if (name is "H4" or "H8" or "H16")
                types = [free,..(name=="H4"?new[]{3}:new[]{3,6}).SelectMany(h=>
                    new[]{0,6,3,5}.Select(mask=>Stabilized(group,h,mask)))];
            return new Field(name, p, [.. group], types);
        }


        private static readonly Lazy<OrbitLibrary> Library = new(() =>
        {
            using var stream = typeof(RankGpu).Assembly.GetManifestResourceStream("RankOrbitSeeds.json")!;
            return JsonSerializer.Deserialize<OrbitLibrary>(stream)!;
        });

        // Fields contain only immutable projection tables. Reuse them
        // across batches, including the stabilized sector maps.
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<(string Name, int P), Field> SignedFields = new();
        private static Field Tables(string name, int p) => SignedFields.GetOrAdd((name, p),
            key => SignedField(key.Name, key.P, Library.Value));

        // Column images give one tied variable per coordinate of the
        // representative. These subgroups preserve the three tensor modes.
        internal static int[][] SignedColumns(string name, int p) =>
            Tables(name, p).Maps[0];
    }
}
