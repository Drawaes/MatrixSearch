internal static partial class RankGpu
{
    internal static void SingularAudit(string[] args) => Pencils.SingularAudit(args.Length > 0 ? int.Parse(args[0]) : 2048);
    private static partial class Pencils
    {
        // If r is invertible, transfer both visible legs into the third
        // space without inverting p or q. Each visible pair maps to
        // proportional vectors, even when one of them maps to zero.
        private static int SingularSkew(int[][] slices, int[] mr, int[] mp, int[] mq, int r)
        {
            var inv = Transpose(Inverse(mr));
            int[] left = Transpose(mp).Select(x => Mul(x, inv)).ToArray();
            var trans = Transpose(mq);
            int[] right = inv.Select(x => Mul(x, trans)).ToArray();
            return SkewDimension(slices, mp, mq, r, null, left, right);
        }
        // The adjugate version also holds on singular slices. The adjugate
        // vanishes below rank seven. At seven it is an outer product.
        private static bool SingularAdj(int[] mr, int[] mp, int[] mq)
        {
            var k = Null(mr);
            if (k.Length > 1)
                return true;
            if (k.Length == 0)
                throw new ArgumentException("Expected singular slice");
            int u = Mul(k[0], mp), v = Mul(Null(Transpose(mr))[0], Transpose(mq));
            return u == 0 || v == 0 || Normalize(u) == Normalize(v);
        }
        public static void TestSingular()
        {
            var rng = new Random(3381);
            for (int trial = 0; trial < 120; trial++)
            {
                var terms = new int[15 * 24];
                int[] dirs = [255, 254, trial % 2 == 0 ? 252 : 255];
                for (int i = 0; i < 8; i++)
                    for (int a = 0; a < 3; a++)
                        terms[i * 24 + a * 8 + i] = 1;
                for (int i = 8; i < 15; i++)
                    for (int a = 0; a < 3; a++)
                    {
                        int s = 0;
                        for (int j = 0; j < 7; j++)
                        {
                            int x = terms[i * 24 + a * 8 + j] = rng.Next(3);
                            s += x * At(dirs[a], j);
                        }
                        terms[i * 24 + a * 8 + 7] = Mod(-s, 3);
                    }
                var tensor = Array.ConvertAll(Tensor(terms), x => Mod((int)x, 3));
                for (int op = 0; op < 36; op++)
                {
                    int a = op % 3, j = rng.Next(8), k = (j + 1 + rng.Next(7)) % 8, stride = 64 >> (3 * a);
                    for (int h = 0; h < 512; h++)
                        if (h / stride % 8 == j)
                            tensor[h] = (tensor[h] + tensor[h + (k - j) * stride]) % 3;
                    dirs[a] = Plus(dirs[a], Scaled(unit[k], Mod(-At(dirs[a], j), 3)));
                }
                var s0 = PolarSlices(tensor, 0);
                var mr = PolarSlice(s0, dirs[0]);
                var mp = PolarSlice(PolarSlices(tensor, 1), dirs[1]);
                var mq = PolarSlice(PolarSlices(tensor, 2), dirs[2]);
                if (SingularSkew(s0, mr, mp, mq, dirs[0]) is >= 0 and < 7 || !SingularAdj(mp, mq, mr))
                    throw new Exception("Lost singular plant");
            }
            Console.WriteLine("120 singular polar and adjugate controls passed.");
        }

        private static void AllSingular(int[][][] matrices)
        {
            // For each fixed rank-seven slice, every valid pair must have
            // matching projective images or at least one zero image. Join
            // the shortest such lists first. Lower ranks impose no condition.
            var left = new ushort[3][][];
            var right = new ushort[3][][];
            for (int a = 0; a < 3; a++)
            {
                var l = matrices[(a + 1) % 3];
                var r = matrices[(a + 2) % 3].Select(Transpose).ToArray();
                left[a] = new ushort[matrices[a].Length][];
                right[a] = new ushort[matrices[a].Length][];
                for (int j = 0; j < matrices[a].Length; j++)
                {
                    var m = matrices[a][j];
                    int[] k = Null(m);
                    int x = k.Length == 1 ? k[0] : 0, y = k.Length == 1 ? Null(Transpose(m))[0] : 0;
                    ushort Key(int v) => (ushort)(v == 0 ? 0 : Normalize(v));
                    left[a][j] = l.Select(t => Key(Mul(x, t))).ToArray();
                    right[a][j] = r.Select(t => Key(Mul(y, t))).ToArray();
                }
            }
            int n = matrices[0].Length, m1 = matrices[1].Length, m2 = matrices[2].Length;
            long first = 0, second = 0, third = 0, naive = 0, check = 0;
            int[] any = Enumerable.Range(0, m2).ToArray();
            static bool Ok(int u, int v) => u == 0 || v == 0 || u == v;
            for (int i = 0; i < n; i++)
            {
                var map = any.GroupBy(k => right[0][i][k]).ToDictionary(g => g.Key, g => g.ToArray());
                var zero = map.GetValueOrDefault((ushort)0, []);
                for (int j = 0; j < m1; j++)
                {
                    ushort x = left[0][i][j];
                    var same = x == 0 ? any : map.GetValueOrDefault(x, []);
                    if (i < 8 && j < 8)
                        foreach (int k in any)
                        {
                            var a = matrices[0][i];
                            var b = matrices[1][j];
                            var c = matrices[2][k];
                            if (SingularAdj(a, b, c) && SingularAdj(b, c, a) && SingularAdj(c, a, b))
                                naive++;
                        }
                    for (int pass = 0; pass < (x == 0 ? 1 : 2); pass++)
                    {
                        var list = pass == 0 ? same : zero;
                        first += list.Length;
                        foreach (int k in list)
                        {
                            if (!Ok(left[1][j][k], right[1][j][i]))
                                continue;
                            second++;
                            if (!Ok(left[2][k][i], right[2][k][j]))
                                continue;
                            third++;
                            if (i < 8 && j < 8)
                                check++;
                        }
                    }
                }
            }
            if (check != naive)
                throw new Exception("Singular join mismatch");
            Console.WriteLine($"All-singular triples={(long)n * m1 * m2} first={first} second={second} third={third} cross-check={check}");
        }
        public static void SingularAudit(int cap)
        {
            if (cap < 0)
                throw new ArgumentOutOfRangeException(nameof(cap));
            TestSingular();
            var watch = System.Diagnostics.Stopwatch.StartNew();
            var tensor = FieldTarget(3);
            var slices = Enumerable.Range(0, 3).Select(j => PolarSlices(tensor, j)).ToArray();
            var tables = slices.Select(s => points.ToDictionary(t => t, t => PolarSlice(s, t))).ToArray();
            var singular = tables.Select(t => t.Where(v => Reduce(v.Value, new int[8]) < 8).Select(v => v.Key).ToHashSet()).ToArray();
            var rng = new Random(92812);
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                var s = slices[a];
                var rs = points.Where(r => !singular[a].Contains(r)).ToArray();
                var data = rs.SelectMany(r => PolarRows(s, r)!).ToArray();
                var ranks = PolarCheck(data, points);
                int[] sample = Enumerable.Range(0, ranks.Length).Where(i => ranks[i] < 8).ToArray();
                rng.Shuffle(sample);
                int trials = 0, low = 0, rejected = 0, passed = 0, one = 0, two = 0;
                foreach (int i in sample)
                {
                    int r = rs[i / 3280], q = points[i % 3280];
                    var ker = Null(PolarImages(data.AsSpan(i / 3280 * 168, 168), q));
                    foreach (int t in points)
                    {
                        if (((t | t >> 8) & 255) >= (1 << ker.Length))
                            continue;
                        int p = Normalize(Mul(t, ker));
                        bool left = singular[b].Contains(p), right = singular[c].Contains(q);
                        if (!left && !right)
                            continue;
                        if (left && right)
                            one++;
                        else
                            two++;
                        int d = SingularSkew(s, tables[a][r], tables[b][p], tables[c][q], r);
                        if (d < 0)
                            low++;
                        else if (d < 7)
                            rejected++;
                        else
                            passed++;
                        trials++;
                        if (cap != 0 && trials >= cap)
                            break;
                    }
                    if (cap != 0 && trials >= cap)
                        break;
                }
                Console.WriteLine($"Axis {a}: pairs={ranks.Length}, candidatePairs={sample.Length}, triples={trials}, one={one}, two={two}, rejected={rejected}, lowerDimension={low}, retained={passed}, capped={cap > 0 && trials == cap}");
            }
            var all = singular.Select(s => s.ToArray()).ToArray();
            if (cap == 0)
                AllSingular(all.Select((l, a) => l.Select(x => tables[a][x]).ToArray()).ToArray());
            int count = 100000, exclude = 0;
            for (int h = 0; h < count; h++)
            {
                var m = Enumerable.Range(0, 3).Select(a => tables[a][all[a][rng.Next(all[a].Length)]]).ToArray();
                for (int a = 0; a < 3; a++)
                    if (!SingularAdj(m[a], m[(a + 1) % 3], m[(a + 2) % 3]))
                    {
                        exclude++;
                        break;
                    }
            }
            Console.WriteLine($"All-singular sample={count} rejected={exclude} retained={count - exclude} elapsed={watch.ElapsedMilliseconds}ms");
        }
    }
}
