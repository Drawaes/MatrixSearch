using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        internal static readonly Lazy<int[][]> Binary = new(() =>
        {
            var original = RankBinary.Read("upstream/schemes/schemes/known/alpha_tensor/factorizations_f2.npz", 4, 47);
            using var file = JsonDocument.Parse(File.ReadAllBytes("fixtures/binary47.json"));
            int[][] family = [original, .. file.RootElement.GetProperty("seeds").Deserialize<int[][]>()!];
            if (family.Length != 48)
                throw new InvalidDataException("Expected 47 binary exchanges");
            foreach (var f in family)
            {
                if (f.Length != 47 * Width)
                    throw new InvalidDataException("Binary seed rank");
                Verify(f, 2, 1);
            }
            return family;
        });

        internal static readonly Lazy<HashSet<string>> Obstructed = new(() =>
        {
            var keys = Binary.Value.Select(f => Key(Pack(f), 2)).ToHashSet();
            if (keys.Count != 48)
                throw new InvalidDataException("Repeated binary exchange");
            return keys;
        });

        // A row consists of a checksum, a repeated-term flag and all 47
        // products. CUDA verifies the complete multiset on a checksum match.
        private static void PackRow(Span<ulong> row, ReadOnlySpan<ulong> terms)
        {
            uint hash = 0;
            foreach (ulong term in terms)
                hash = unchecked(hash + (uint)term + (uint)(term >> 32));
            row[0] = hash;
            for (int i = 1; i < terms.Length; i++)
                if (terms[..i].Contains(terms[i]))
                {
                    row[0] |= 1UL << 32;
                    break;
                }
            terms.CopyTo(row[1..]);
        }

        internal static readonly Lazy<ulong[]> DeviceKnown = new(() =>
        {
            var rows = new ulong[48 * 48];
            for (int i = 0; i < 48; i++)
                PackRow(rows.AsSpan(i * 48, 48), RankBinary.Pack(Binary.Value[i]));
            return rows;
        });

        // Hits survives checkpoints independently of the graph. Only exact
        // binary rank-47 keys belong in this filter, never a lower rank or
        // an equivalence signature. Rebuild after a new raw return.
        internal ulong[] Catalogue(int[]? representative)
        {
            const string prefix = "2/1/";
            const int encodedLength = (47 * sizeof(ulong) + 2) / 3 * 4;
            string? selected = representative?.Length == 47 * Width ? Key(Pack(representative), 2) : null;
            if (selected != null && (Obstructed.Value.Contains(selected) || Hits.Contains(prefix + selected)))
                selected = null;
            var keys = Hits.Where(k => k.Length == prefix.Length + encodedLength &&
                k.StartsWith(prefix, StringComparison.Ordinal)).ToArray();
            if (keys.Length == 0 && selected == null)
                return DeviceKnown.Value;
            var rows = new ulong[48 * (48 + keys.Length + (selected == null ? 0 : 1))];
            DeviceKnown.Value.CopyTo(rows, 0);
            int offset = 48 * 48;
            Span<ulong> terms = stackalloc ulong[47];
            foreach (string key in keys)
            {
                if (!Convert.TryFromBase64Chars(key.AsSpan(prefix.Length), MemoryMarshal.AsBytes(terms), out int bytes) ||
                    bytes != 47 * sizeof(ulong))
                    throw new InvalidDataException("Invalid binary return key");
                PackRow(rows.AsSpan(offset, 48), terms);
                offset += 48;
            }
            if (selected != null)
                PackRow(rows.AsSpan(offset), RankBinary.Pack(representative!));
            return rows;
        }

        private static readonly Lazy<int[][][]> Seven = new(() =>
            JsonSerializer.Deserialize<Scheme[]>(File.ReadAllBytes("fixtures/rank7.json"))!
                .Select(s => s.Terms.Select(t => t.U.Concat(t.V).Concat(t.W).ToArray()).ToArray()).ToArray());

        // Each outer product computes a separate 2x2 multiplication. Its
        // inner formula can change independently of the other six.
        internal static int[] Square(Random random, bool uniform)
        {
            var library = Seven.Value;
            var f = new int[49 * Width];
            int index = 0;
            foreach (int[] u in library[0])
            {
                int[][] inner = library[uniform ? 0 : random.Next(library.Length)];
                // Sign variants coincide over F2. Shear an inner index
                // independently for each outer product to change support.
                int axis = random.Next(3), dst = random.Next(2);
                foreach (int[] v in inner)
                {
                    int[] w = uniform ? v : Sandwich(v, 0, 2, axis, dst, 1 - dst);
                    for (int a = 0; a < 12; a += 4)
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++)
                                f[index++] = u[a + i / 2 * 2 + j / 2] * w[a + i % 2 * 2 + j % 2];
                }
            }
            return f;
        }

        public long Binary48Starts { get; set; }
        public long Binary49Starts { get; set; }
        public List<Parent> Square48 { get; set; } = [];
        public long Square48Starts { get; set; }

        // Keep the two uninterrupted construction families separate.
        internal void KeepIndependentReturns(List<Parent> samples, SourceStats profile, Action<Parent> accepted, bool block)
        {
            var bank = block ? Block48 : Square48;
            DependencySearch? check = null;
            foreach (var sample in samples)
            {
                if (sample.Data.Length != 48 * Width)
                    continue;
                int[] f = Unpack(sample);
                if (bank.Any(parent => Changed(Unpack(parent), f) < 3))
                {
                    profile.RejectedSimilar++;
                    continue;
                }
                check ??= new DependencySearch(2);
                if (check.Analyze(f, false).Relations.Count != 0)
                {
                    profile.RejectedDependent++;
                    continue;
                }
                Verify(f, 2, 1);
                if (bank.Count >= 16)
                    bank.RemoveAt(0);
                bank.Add(sample);
                if (block)
                    BlockAccepted++;
                else
                    SquareAccepted++;
                profile.Accepted48++;
                accepted(sample);
            }
        }

        // The rational 48-product grid has poles at two. Build a separate
        // binary bank by exchanging two terms of a 47-product identity and
        // walking at constant rank. Keep only sums whose three pair matrices
        // each have full column rank, with no single-step linear collapse.
        internal static readonly Lazy<int[][]> Binary48 = new(() =>
        {
            var rng = new Random(73429);
            var builder = new LiveWalk();
            var check = new DependencySearch(2);
            var bank = new List<int[]>();
            var keys = new HashSet<string>();
            for (int trial = 0; trial < 512 && bank.Count < 24; trial++)
            {
                var root = Binary.Value[trial % Binary.Value.Length];
                var f = builder.Exchange(root, 2, rng);
                int[]? best = null;
                int distance = 2;
                for (int step = 0; step < 40; step++)
                {
                    var moves = RankBinary.Moves(f, 16);
                    if (moves.Length == 0)
                        break;
                    var move = moves[rng.Next(moves.Length)];
                    RankBinary.Flip(f, 16, move);
                    if (!HasProducts(f))
                    {
                        RankBinary.Flip(f, 16, move);
                        continue;
                    }
                    int changed = Changed(root, f);
                    if (changed <= distance || check.Analyze(f, false).Relations.Count != 0)
                        continue;
                    distance = changed;
                    best = (int[])f.Clone();
                }
                if (best == null || !keys.Add(Key(Pack(best), 2)))
                    continue;
                Verify(best, 2, 1);
                bank.Add(best);
            }
            if (bank.Count == 0)
                throw new InvalidDataException("No independent binary rank-48 seeds");
            return bank.ToArray();
        });

        internal static int[] Sandwich(int[] f, int p, int side, int a, int dst, int src)
        {
            int size = side * side;
            int[] g = (int[])f.Clone();
            for (int t = 0; t < f.Length; t += 3 * size)
                for (int h = 0; h < side; h++)
                {
                    int l = t + size * a + side * dst + h, r = t + size * ((a + 2) % 3) + side * h + src;
                    int x = f[l] + f[l + side * (src - dst)], y = f[r] - f[r + dst - src];
                    g[l] = p == 0 ? x : Mod(x, p);
                    g[r] = p == 0 ? y : Mod(y, p);
                }
            return g;
        }

        // Replace two products by (A+kD)BC + D(E-qB)F + DB(qF-kC).
        // Over F2 prefer A+D matching a third factor to provide a flip
        // outside the three products involved in the exchange.
        internal int[] Exchange(int[] f, int p, Random random)
        {
            int n = f.Length / Width;
            ulong[]? words = p == 2 ? RankBinary.Pack(f) : null;
            for (int trial = 0; trial < 64; trial++)
            {
                int i = random.Next(n), j = (i + random.Next(1, n)) % n;
                int a = random.Next(3) * 16, b = (a + (random.Next(2) + 1) * 16) % Width, c = 48 - a - b;
                bool aligned = false;
                if (words != null && trial < 48)
                {
                    ulong mask = 65535UL << a, difference = (words[i] ^ words[j]) & mask;
                    foreach (ulong word in words)
                        if ((word & mask) == difference)
                        {
                            aligned = true;
                            break;
                        }
                    if (!aligned)
                        continue;
                }
                int k = p == 0 ? 2 * random.Next(2) - 1 : random.Next(1, p);
                int q = p == 0 ? 2 * random.Next(2) - 1 : random.Next(1, p);
                int Reduce(int x) => p == 0 ? x : Mod(x, p);
                i *= Width;
                j *= Width;
                int[] g = [.. f, .. f.AsSpan(i, Width)];
                for (int h = 0; h < 16; h++)
                {
                    g[i + a + h] = Reduce(f[i + a + h] + k * f[j + a + h]);
                    g[j + b + h] = Reduce(f[j + b + h] - q * f[i + b + h]);
                    g[f.Length + a + h] = f[j + a + h];
                    g[f.Length + c + h] = Reduce(q * f[j + c + h] - k * f[i + c + h]);
                }
                if (!HasProducts(g) || g.AsSpan().ContainsAnyExceptInRange(-127, 127))
                    continue;
                Exchanges++;
                if (aligned)
                    Aligned++;
                return g;
            }
            throw new InvalidDataException("No admissible walk exchange");
        }

        public Queue<Hit> ToDefect { get; set; } = [];
        public long DefectSent { get; set; }

        // Equivalent per-product rescalings should not consume separate
        // slots. Normalize the first two factors and absorb their weights
        // in the third, preserving the complete ordered tensor.
        private static int[] NormalizeProducts(int[] factors, int p)
        {
            var f = (int[])factors.Clone();
            for (int t = 0; t < f.Length; t += Width)
                for (int a = t; a < t + 32; a += 16)
                {
                    int first = f.AsSpan(a, 16).IndexOfAnyExcept(0);
                    if (first < 0)
                        throw new InvalidDataException("Empty product in walk bridge");
                    int x = f[a + first], inverse = Reciprocal(x, p);
                    for (int k = 0; k < 16; k++)
                    {
                        f[a + k] = f[a + k] * inverse % p;
                        f[t + 32 + k] = f[t + 32 + k] * x % p;
                    }
                }
            return f;
        }

        internal void Bridge(int p, List<Parent> samples, Action<Parent>? accepted = null)
        {
            // Sample after replay, so multi-step reductions can also feed
            // the defect solver. Reserve half the capacity for each field.
            int sent = 0;
            var existing = ToDefect.Concat(Offers).Where(x => x.P == p && x.Factors.Length == 48 * Width)
                .Select(x => NormalizeProducts(x.Factors, p)).ToList();
            foreach (var item in samples.Where(x => x.Data.Length == 48 * Width).OrderByDescending(x => x.Changed))
            {
                if (sent == 2 || ToDefect.Count >= 24 || ToDefect.Count(x => x.P == p) >= 8)
                    break;
                var f = NormalizeProducts(Unpack(item), p);
                if (existing.Any(x => Changed(f, x) < 4))
                    continue;
                Verify(f, p, 1);
                if (!Remember("defect/" + Key(Pack(f), p), p, 1))
                    continue;
                ToDefect.Enqueue(new Hit(p, 1, f));
                existing.Add(f);
                sent++;
                DefectSent++;
                accepted?.Invoke(item);
            }
        }

        // Capture transient states before the next split can discard them.
        // Only uninterrupted construction batches populate their banks.
        internal void Capture48(int p, int count, int[][] seeds, sbyte[] early, int[] events, Journal journal)
        {
            var candidates = new List<Parent>();
            var positions = new Dictionary<byte[], int>();
            var seen = new HashSet<string>();
            for (int slot = 0; slot < 32; slot++)
            {
                int pos = events[2 + slot];
                if (pos == 0)
                    continue;
                int lane = pos & 65535, step = pos >> 16;
                if (lane >= count || step is < 1 or > 1024 || (slot < 16) != (step <= 32))
                    throw new InvalidDataException("Invalid GPU rank-48 sample");
                var data = early.AsSpan(slot * 48 * Width, 48 * Width);
                journal.Profile.SnapshotSlots++;
                if (!seen.Add(Key(data, p)))
                {
                    journal.Profile.DuplicateSnapshots++;
                    continue;
                }
                int[] f = Expand(data);
                Verify(f, p, 1);
                EarlyVerified++;
                journal.Profile.VerifiedSnapshots++;
                if (p == 2 && !journal.Independent)
                {
                    journal.Profile.Ineligible48++;
                    continue;
                }
                if (journal.IsBlock)
                    BlockCaptures++;
                else if (p == 2)
                    SquareCaptures++;
                int[] root = seeds[lane % seeds.Length];
                int distance = Changed(root, f);
                if (root.Length == f.Length && Changed(NormalizeProducts(root, p), NormalizeProducts(f, p)) == 0)
                    continue;
                var parent = new Parent(MemoryMarshal.AsBytes(data).ToArray(), distance, null);
                candidates.Add(parent);
                positions.Add(parent.Data, pos);
            }
            if (candidates.Count == 0)
                return;
            if (p == 2)
            {
                KeepIndependentReturns(candidates, journal.Profile, item =>
                {
                    ObserveBinary(-1, Unpack(item), false, journal);
                    int pos = positions[item.Data];
                    journal.Save(journal.ReturnKind, pos & 65535, pos >> 16, item.Data);
                }, journal.IsBlock);
            }
            else
            {
                Bridge(p, candidates, item =>
                {
                    EarlyDefect++;
                    if (journal.DefectRecorded)
                        return;
                    int pos = positions[item.Data];
                    journal.Save("defect", pos & 65535, pos >> 16, item.Data);
                    journal.DefectRecorded = true;
                });
            }
        }

        public List<Hit> Offers { get; set; } = [];
        public long Offered { get; set; }
        public long CompletionStarts { get; set; }
        public long ChartStarts { get; set; }
        public long LaurentStarts { get; set; }

        // Accept only complete identities, or a residual with an exact
        // one-product factorization reconstructed from a nonzero pivot.
        public bool Offer(int p, int[] factors)
        {
            if (p is not (3 or 5 or 7) || factors.Length % Width != 0 ||
                factors.Length / Width is < 46 or > 49 || !HasProducts(factors) ||
                factors.AsSpan().ContainsAnyExceptInRange(0, p - 1))
                return false;
            var f = (int[])factors.Clone();
            int[] residual = FieldResidual(f, p);
            int pivot = residual.AsSpan().IndexOfAnyExcept(0);
            if (pivot >= 0)
            {
                if (f.Length > 47 * Width)
                    return false;
                int inv = Reciprocal(residual[pivot], p);
                int offset = f.Length;
                Array.Resize(ref f, offset + Width);
                for (int h = 0; h < 16; h++)
                {
                    f[offset + h] = residual[256 * h + pivot % 256];
                    f[offset + 16 + h] = residual[(pivot & ~240) + 16 * h] * inv % p;
                    f[offset + 32 + h] = residual[(pivot & ~15) + h] * inv % p;
                }
                if (FieldResidual(f, p).AsSpan().ContainsAnyExcept(0))
                    return false;
            }
            Verify(f, p, 1);
            if (f.Length <= 47 * Width)
            {
                int before = Hits.Count;
                Inspect(Pack(f), p, 1, -1);
                return before != Hits.Count;
            }
            return RememberOffer(p, f);
        }

        private bool RememberOffer(int p, int[] f)
        {
            string key = Key(Pack(f), p);
            if (Offers.Any(x => x.P == p && Key(Pack(x.Factors), p) == key) ||
                !Remember("offer/" + key, p, 1))
                return false;
            if (Offers.Count >= 24)
                Offers.RemoveAt(0);
            Offers.Add(new Hit(p, 1, (int[])f.Clone()));
            Offered++;
            return true;
        }

        private int[] Alternative(int p, bool chart, Random random)
        {
            for (int trial = 0; trial < 24; trial++)
            {
                int[] point;
                if (chart)
                    point = ChartBank.Value[random.Next(ChartBank.Value.Length)];
                else
                {
                    var (a, b) = LaurentParameters[random.Next(LaurentParameters.Length)];
                    point = LaurentPoint(a, b);
                }
                int[]? f;
                if (p == 0)
                {
                    const int unit = Scale / 16;
                    if (point.Any(x => x % unit != 0 || Math.Abs(x / unit) > 127))
                        continue;
                    f = Array.ConvertAll(point, x => x / unit);
                }
                else
                {
                    f = FieldPoint(point, Scale, p, out int zeros);
                    if (f == null)
                        continue;
                    if (zeros != 0)
                    {
                        int[] reduced = f.Chunk(Width).Where(HasProducts).SelectMany(t => t).ToArray();
                        Inspect(Pack(reduced), p, 1, -1);
                        continue;
                    }
                }
                if (chart)
                    ChartStarts++;
                else
                    LaurentStarts++;
                return f;
            }
            return p == 0 ? ExpansionControl.Value : FieldPoint(ExpansionControl.Value, 16, p, out _)!;
        }

        private int[][] Fresh(int p, int rank, int count, long pass, Random random)
        {
            int size = Math.Min(count, rank == 47 ? 48 : 8);
            var seeds = new int[size][];
            for (int i = 0; i < size; i++)
            {
                int[] f;
                if (rank == 47)
                {
                    // Keep the obstructed family in its original coordinates.
                    f = Binary.Value[(int)((pass * size + i) % 48)];
                }
                else
                {
                    bool alternate = rank == 48 && (i != 0 || pass % 3 != 0);
                    f = alternate ? Alternative(p, (pass + i) % 2 == 0, random) :
                        rank == 48 ? ExpansionControl.Value : Square(random, i == 0);
                    if (p != 0 && !alternate)
                    {
                        int scale = rank == 48 ? Reciprocal(16 % p, p) : 1;
                        f = Array.ConvertAll(f, x => Mod(x * scale, p));
                    }
                    if (i != 0 && p != 2)
                    {
                        int dst = random.Next(4);
                        var mixed = Sandwich(f, p, 4, random.Next(3), dst, (dst + random.Next(1, 4)) % 4);
                        if (!mixed.AsSpan().ContainsAnyExceptInRange(-127, 127))
                        {
                            f = mixed;
                            Sandwiches++;
                        }
                    }
                }
                seeds[i] = pass % 2 == 0 ? f : Exchange(f, p, random);
            }
            return seeds;
        }
    }
}
