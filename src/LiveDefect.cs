internal static unsafe partial class RankGpu
{
    private sealed class LiveDefect
    {
        // Only archive and pending entries survive a step. Factors are canonical residues.
        // Support packs a tensor address and its nonzero target-minus-current residue.
        public sealed record Entry(byte[] Factors, int Errors, int[] Defects, int[] Support, int[] ResidualRanks)
        {
            internal int Minimum => Math.Min(Defects[0], Math.Min(Defects[1], Defects[2]));
            internal int Total => Defects[0] + Defects[1] + Defects[2];
        }

        public sealed class Population(int p, int rank)
        {
            public int P { get; init; } = p;
            public int Rank { get; init; } = rank;
            public List<Entry> Pending { get; set; } = [];
            public Entry[] Archive { get; set; } = [];
            public long Steps { get; set; }
            public long Proposals { get; set; }
            public long Seeds { get; set; }
            public long Offers { get; set; }
            public long Recodes { get; set; }
            public long PairMoves { get; set; }
            public long SupportMoves { get; set; }
            public long Crossovers { get; set; }
            public long Duplicates { get; set; }
            public long Admitted { get; set; }
            public long Checks { get; set; }
            public long Exact { get; set; }
            public double GpuMs { get; set; }
        }

        public Population[] Pools { get; set; } =
            [new(3, 47), new(3, 46), new(5, 47), new(5, 46), new(101, 47), new(101, 46)];

        public LiveDefect() { }

        private Population Pool(int p, int rank)
        {
            if (p is not (3 or 5 or 101)) throw new ArgumentOutOfRangeException(nameof(p));
            if (rank is not (46 or 47)) throw new ArgumentOutOfRangeException(nameof(rank));
            return Pools.Single(s => s.P == p && s.Rank == rank);
        }

        public object Summary() => Pools.Select(s => new
        {
            s.P, s.Rank, s.Steps, s.Proposals, Orientations = 3 * s.Proposals, s.GpuMs,
            s.Seeds, s.Offers, Pending = s.Pending.Count, Size = s.Archive.Length,
            s.Recodes, s.PairMoves, s.SupportMoves, s.Crossovers, s.Duplicates, s.Admitted, s.Checks, s.Exact,
            BestErrors = s.Archive.FirstOrDefault()?.Errors,
            BestDefects = s.Archive.FirstOrDefault()?.Defects,
            ResidualRanks = s.Archive.FirstOrDefault()?.ResidualRanks,
            LegMinima = Enumerable.Range(0, 3).Select(a => s.Archive.Min(e => (int?)e.Defects[a])).ToArray(),
            BestSum = s.Archive.Min(e => (int?)e.Total)
        }).ToArray();

        public int[]? BestTernary()
        {
            var s = Pool(3, 47);
            var best = s.Archive.Concat(s.Pending).MinBy(e => e.Errors);
            return best == null ? null : Expand(best.Factors);
        }

        public void Offer(int[] x)
        {
            Seed(x, 3);
            Pool(3, x.Length / Width).Offers++;
        }

        public void Seed(int[] x, int p)
        {
            if (x.Length % Width != 0) throw new ArgumentException("Incomplete product", nameof(x));
            var s = Pool(p, x.Length / Width);
            var values = Array.ConvertAll(x, v => Mod(v, p));
            if (!HasProducts(values)) throw new ArgumentException("Zero factor", nameof(x));
            byte[] f = Pack(values);
            if (s.Pending.Concat(s.Archive).Any(e => e.Factors.AsSpan().SequenceEqual(f))) return;
            int[] support = Sparse(FieldResidual(values, p));
            s.Pending.Add(new(f, support.Length, [], support, []));
            s.Seeds++;
        }

        private static byte[] Pack(int[] x) => Array.ConvertAll(x, v => checked((byte)v));
        private static int[] Expand(byte[] x) => Array.ConvertAll(x, v => (int)v);

        private static int[] Sparse(int[] residual)
        {
            var support = new int[residual.Count(v => v != 0)];
            int j = 0;
            for (int i = 0; i < residual.Length; i++)
                if (residual[i] != 0) support[j++] = (i << 8) | residual[i];
            return support;
        }

        // Recompute Hamming errors on admission and record all three flattening ranks.
        private static Entry Inspect(Entry e, int p)
        {
            int[] x = Expand(e.Factors);
            int[] residual = FieldResidual(x, p);
            int[] support = Sparse(residual);
            if (!HasProducts(x) || support.Length != e.Errors)
                throw new InvalidDataException("Discovery Hamming or product mismatch");
            int[] ranks = new int[3];
            for (int a = 0; a < 3; a++)
            {
                var basis = new ModularRows(256, p);
                for (int i = 0; i < 16; i++)
                {
                    int[] row = new int[256];
                    for (int j = 0; j < 256; j++) row[j] = residual[Index47(a, i, j)];
                    basis.Add(row);
                }
                ranks[a] = basis.Count;
                // Projecting the residual modulo the pair span can only lower its rank.
                if (e.Defects[a] > ranks[a]) throw new InvalidDataException("Defect exceeds residual rank");
            }
            return e with { Factors = (byte[])e.Factors.Clone(), Support = support, ResidualRanks = ranks };
        }

        // Candidate buffers are shared by the six populations and excluded from JSON.
        private readonly byte[][][] buffers = [[], []];
        private byte[] input = [];
        private int[] scores = [];

        public int[]? Step(int p, int rank, int seed, int count)
        {
            var s = Pool(p, rank);
            if (count is < 1 or > 65536) throw new ArgumentOutOfRangeException(nameof(count));
            int size = rank * Width;
            if (s.Archive.Length == 0 && s.Pending.Count == 0)
                Seed(Array.ConvertAll(CutSeeds()[0].Terms[..size], v => v == 2 ? -1 : v), p);
            var rng = new Random(seed);
            int pending = Math.Min(count, s.Pending.Count);
            ref byte[][] proposals = ref buffers[rank - 46];
            if (proposals.Length < count) Array.Resize(ref proposals, count);
            if (input.Length < 3 * count * size) input = new byte[3 * count * 47 * Width];
            if (scores.Length < 3 * count) scores = new int[3 * count];

            for (int i = 0; i < count; i++)
            {
                // Each rotation places one of A,B,C first for the free-leg kernel.
                byte[] f = proposals[i] ??= new byte[size];
                if (i < pending) s.Pending[i].Factors.CopyTo(f, 0);
                else Evolve(s, f, i - pending, rng);
                Span<byte> dst = input.AsSpan(3 * i * size, 3 * size);
                f.CopyTo(dst);
                for (int t = 0; t < size; t += Width)
                {
                    f.AsSpan(t + 16, 32).CopyTo(dst[(size + t)..]);
                    f.AsSpan(t, 16).CopyTo(dst[(size + t + 32)..]);
                    f.AsSpan(t + 32, 16).CopyTo(dst[(2 * size + t)..]);
                    f.AsSpan(t, 32).CopyTo(dst[(2 * size + t + 16)..]);
                }
            }

            float ms;
            fixed (byte* x = input)
            fixed (int* z = scores)
            {
                int rc = Discover(p, rank, rank, 0, 0, 3 * count, 1, 0, (sbyte*)x, null, z, out ms);
                if (rc != 0) throw new InvalidOperationException($"Discovery GPU error {rc}");
            }

            var pool = new List<Entry>(count + s.Archive.Length);
            pool.AddRange(s.Archive);
            int[]? hit = null;
            for (int i = 0; i < count; i++)
            {
                int errors = scores[3 * i] >> 5;
                var d = new int[3];
                for (int a = 0; a < 3; a++)
                {
                    int score = scores[3 * i + a];
                    d[a] = score & 31;
                    if ((uint)errors > 4096 || score >> 5 != errors || d[a] > Math.Min(16, errors))
                        throw new InvalidDataException("Inconsistent discovery scores");
                }
                var e = new Entry(proposals[i], errors, d, [], []);
                if (e.Minimum == 0 && hit == null) hit = Complete(e, p, rng);
                pool.Add(e);
            }
            s.Archive = Select(s, pool, rng);
            s.Pending.RemoveRange(0, pending);
            s.Steps++;
            s.Proposals += count;
            s.GpuMs += ms;
            if (hit != null) s.Exact++;
            return hit;
        }

        private static int[] Complete(Entry e, int p, Random rng)
        {
            int[] x = Expand(e.Factors);
            if (e.Errors != 0)
            {
                int axis = Array.IndexOf(e.Defects, 0);
                if (axis < 0 || RankSpanProjection.Axis(x, p, axis, rng) != 0)
                    throw new InvalidDataException("Unconfirmed zero defect");
                if (!HasProducts(x)) x = FillProducts(x, p);
            }
            if (!HasProducts(x) || FieldResidual(x, p).AsSpan().ContainsAnyExcept(0))
                throw new InvalidDataException("Discovery identity failed full modular validation");
            return x;
        }

        private sealed class FactorComparer : IEqualityComparer<byte[]>
        {
            public bool Equals(byte[]? x, byte[]? y) => x.AsSpan().SequenceEqual(y);
            public int GetHashCode(byte[] x)
            {
                var hash = new HashCode();
                hash.AddBytes(x);
                return hash.ToHashCode();
            }
        }

        private static Entry[] Select(Population s, List<Entry> pool, Random rng)
        {
            // Keep both Pareto fronts, including their endpoints. Within equal scores
            // vary the survivors so neutral changes can accumulate across batches.
            var unique = pool.DistinctBy(e => e.Factors, new FactorComparer()).ToArray();
            s.Duplicates += pool.Count - unique.Length;
            rng.Shuffle(unique);
            var keep = new HashSet<Entry>();
            void Front(Func<Entry, int> defect)
            {
                int errors = int.MaxValue;
                foreach (var e in unique.OrderBy(defect).ThenBy(e => e.Errors))
                    if (e.Errors < errors)
                    {
                        errors = e.Errors;
                        keep.Add(e);
                    }
            }
            Front(e => e.Minimum);
            Front(e => e.Total);
            keep.UnionWith(unique.OrderBy(e => e.Errors).ThenBy(e => e.Total).Take(8));
            for (int a = 0; a < 3; a++)
                keep.UnionWith(unique.OrderBy(e => e.Defects[a]).ThenBy(e => e.Errors).Take(4));
            // Keep a few new intermediates even if their scores are dominated.
            keep.UnionWith(unique.Where(e => e.ResidualRanks.Length == 0).Take(4));

            var next = keep.OrderBy(e => e.Errors).ThenBy(e => e.Total).ToArray();
            for (int i = 0; i < next.Length; i++)
            {
                if (next[i].ResidualRanks.Length != 0) continue;
                next[i] = Inspect(next[i], s.P);
                s.Checks++;
                s.Admitted++;
            }
            return next;
        }

        private static Entry Parent(Population s, Random rng)
        {
            if (s.Archive.Length == 0 || s.Pending.Count > 0 && rng.Next(4) == 0)
                return s.Pending[rng.Next(s.Pending.Count)];
            return s.Archive[rng.Next(4) == 0 ? 0 : rng.Next(s.Archive.Length)];
        }

        private static void Evolve(Population s, byte[] f, int lane, Random rng)
        {
            var parent = Parent(s, rng);
            int p = s.P;
            parent.Factors.CopyTo(f, 0);
            // Recode a small number of whole legs with randomized pivot rows.
            // CPU elimination also checks the archived GPU defect for that leg.
            if (lane < 6)
            {
                int axis = lane % 3;
                if (lane < 3 && s.Archive.Length != 0)
                    parent = s.Archive.MinBy(e => e.Defects[axis])!;
                int[] x = Expand(parent.Factors);
                int d = RankSpanProjection.Axis(x, p, axis, rng);
                if (parent.Defects.Length != 0)
                {
                    if (d != parent.Defects[axis]) throw new InvalidDataException("Discovery leg mismatch");
                    s.Checks++;
                }
                s.Recodes++;
                if (HasProducts(x))
                {
                    for (int i = 0; i < x.Length; i++) f[i] = (byte)x[i];
                    if (!f.AsSpan().SequenceEqual(parent.Factors)) return;
                }
                parent.Factors.CopyTo(f, 0);
            }
            if (lane % 5 == 0 && parent.Support.Length != 0 &&
                Pair(f, parent.Support[rng.Next(parent.Support.Length)], p, rng))
            {
                s.PairMoves++;
                return;
            }
            int leg = 16 * rng.Next(3), a = Width * rng.Next(s.Rank) + leg;
            int b = (a + Width * rng.Next(1, s.Rank)) % f.Length;
            int delta = rng.Next(2) == 0 ? 1 : p - 1;
            switch (rng.Next(7))
            {
                case 0:
                case 1:
                    var donor = Parent(s, rng);
                    int width = rng.Next(2) == 0 ? Width : 16;
                    if (width == Width) { a -= leg; b -= leg; }
                    int source = rng.Next(2) == 0 ? a : b;
                    if (!donor.Factors.AsSpan(source, width).SequenceEqual(f.AsSpan(a, width)))
                    {
                        donor.Factors.AsSpan(source, width).CopyTo(f.AsSpan(a));
                        s.Crossovers++;
                        return;
                    }
                    break;
                case 2:
                    for (int i = 0; i < 16; i++) f[a + i] = (byte)((f[a + i] + delta * f[b + i]) % p);
                    if (f.AsSpan(a, 16).ContainsAnyExcept((byte)0)) return;
                    parent.Factors.AsSpan(a, 16).CopyTo(f.AsSpan(a));
                    break;
                case 3:
                    int pos = a + rng.Next(16);
                    byte old = f[pos];
                    f[pos] = (byte)((old + delta) % p);
                    if (f.AsSpan(a, 16).ContainsAnyExcept((byte)0)) return;
                    f[pos] = old;
                    break;
            }
            // Insert, delete or move support, including in one-sparse factors.
            Span<byte> row = f.AsSpan(a, 16);
            int index = rng.Next(16);
            if (row[index] == 0) row[index] = (byte)delta;
            else
            {
                byte value = row[index];
                row[index] = 0;
                if (!row.ContainsAnyExcept((byte)0) || rng.Next(2) == 0)
                    row[(index + rng.Next(1, 16)) % 16] = value;
            }
            s.SupportMoves++;
        }

        // Change two products on one slice so their combined update repairs a
        // sampled bad coordinate. For invisible pivots use a bilinear cross term.
        private static bool Pair(byte[] f, int packed, int p, Random rng)
        {
            int pivot = packed >> 8, error = packed & 255, rank = f.Length / Width;
            int first = rng.Next(3);
            for (int h = 0; h < 3; h++)
            {
                int leg = (first + h) % 3;
                int a = 16 * leg + ((pivot >> (8 - 4 * leg)) & 15);
                int b = 16 * ((leg + 1) % 3), c = 16 * ((leg + 2) % 3);
                b += (pivot >> (8 - b / 4)) & 15;
                c += (pivot >> (8 - c / 4)) & 15;
                int start = rng.Next(rank);
                for (int j = 0; j < rank; j++)
                {
                    int y = Width * ((start + j) % rank);
                    if (f[y + c] == 0) continue;
                    int u = rng.Next(1, p);
                    if (f[y + a] == 0 && f[y + b] == 0)
                    {
                        f[y + a] = (byte)u;
                        f[y + b] = (byte)(error * Reciprocal(u * f[y + c] % p, p) % p);
                        return true;
                    }
                    if (f[y + b] == 0) continue;
                    int x = (y + Width * rng.Next(1, rank)) % f.Length;
                    int v = Mod(error - u * f[x + b] * f[x + c], p) * Reciprocal(f[y + b] * f[y + c] % p, p) % p;
                    if (v == 0 || f[x + a] + u == p || f[y + a] + v == p) continue;
                    f[x + a] = (byte)((f[x + a] + u) % p);
                    f[y + a] = (byte)((f[y + a] + v) % p);
                    return true;
                }
            }
            return false;
        }
    }
}
