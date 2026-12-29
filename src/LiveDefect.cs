using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        // Only archive and pending entries survive a step. Factors are canonical residues.
        // Support packs a tensor address and its nonzero target-minus-current residue.
        public sealed record Entry(byte[] Factors, int Errors, int[] Defects, int[] Support, int[] ResidualRanks)
        {
            internal bool Trap => Errors == 1 || ResidualRanks is [1, 1, 1];
            // A thin residual can be a split deletion. Keep it available to
            // repair workers without crediting it as a new coupled basin.
            public bool NearDeletion { get; init; }
            internal bool Demoted => NearDeletion || Trap || Errors is > 0 and <= 4 && ResidualRanks.Contains(1);
            internal int Minimum => Math.Min(Defects[0], Math.Min(Defects[1], Defects[2]));
            internal int Total => Defects[0] + Defects[1] + Defects[2];
        }

        public sealed class Population(int p, int rank) : System.Text.Json.Serialization.IJsonOnDeserialized
        {
            public int P { get; init; } = p;
            public int Rank { get; init; } = rank;
            public List<Entry> Pending { get; set; } = [];
            public Entry[] Archive { get; set; } = [];
            public Entry[] Starts { get; set; } = [];
            // Keep projection minima available to whole-leg recodes even
            // when several minima belong to one deletion neighborhood.
            public Entry[] Projection { get; set; } = [];
            public string[] StartNames { get; set; } = [];
            public long IslandGains { get; set; }
            public long ClusterSkips { get; set; }
            public long[] WidthTrials { get; set; } = new long[4];
            public long[] WidthRejected { get; set; } = new long[4];
            public long CachedCuts { get; set; }
            public long EscapeWindows { get; set; }
            public long SketchHits { get; set; }
            public long[] BundleTrials { get; set; } = new long[4];
            public long[] BundleClears { get; set; } = new long[4];
            public long GaugeDuplicates { get; set; }
            public long RepeatedSupports { get; set; }
            public long IndependentTrials { get; set; }
            public long IndependentWindows { get; set; }
            public long Steps { get; set; }
            public long Proposals { get; set; }
            public long Seeds { get; set; }
            public long Offers { get; set; }
            public long Recodes { get; set; }
            public long JointTrials { get; set; }
            public long Joint4 { get; set; }
            public long Joint5 { get; set; }
            public long Joint6 { get; set; }
            public long JointGains { get; set; }
            public Transition[] Transitions { get; set; } = [];
            public long Directed { get; set; }
            public long Replayed { get; set; }
            public long Novel { get; set; }
            public long TransitionGains { get; set; }
            public long TransitionEscapes { get; set; }
            public long TransitionBests { get; set; }
            public Scout[] Scouts { get; set; } = [];
            public Complement[] Complements { get; set; } = [];
            public long UphillAdmissions { get; set; }
            public long ScoutReturns { get; set; }
            public long MultiRepairs { get; set; }
            public long EquationsFixed { get; set; }
            public long PairsStored { get; set; }
            public long Recombined { get; set; }
            public long CrossMixes { get; set; }
            public long Canceled { get; set; }
            public long Witnesses { get; set; }
            public long NonlinearTrials { get; set; }
            public long WitnessCleared { get; set; }
            public long NonlinearGains { get; set; }
            public long NonlinearEscapes { get; set; }
            public long WindowTrials { get; set; }
            public long WindowBridges { get; set; }
            public long WindowPasses { get; set; }
            public long WindowConflicts { get; set; }
            public long WindowExchanges { get; set; }
            public long WindowGains { get; set; }
            public long WindowResumes { get; set; }
            public PartialWindow? Partial { get; set; }
            public long WindowScored { get; set; }
            public long WindowKept { get; set; }
            public long WindowExact { get; set; }
            public long WalkSamples { get; set; }
            public long WalkInvalid { get; set; }
            public long WalkRepeats { get; set; }
            public long WalkFull { get; set; }
            public long WalkDeletions { get; set; }
            public long WalkEscapes { get; set; }
            public long WalkSeedDuplicates { get; set; }
            public Queue<byte[]> RecentWalks { get; set; } = [];
            public long PairMoves { get; set; }
            public long SupportMoves { get; set; }
            public long Crossovers { get; set; }
            public long BoxMoves { get; set; }
            public long CrossoverBoxes { get; set; }
            public long TripleBoxes { get; set; }
            public long CircuitTrials { get; set; }
            public long CircuitClosures { get; set; }
            public long CircuitProjections { get; set; }
            public long RewriteChildren { get; set; }
            public long TrapBypasses { get; set; }
            public long Duplicates { get; set; }
            public long Admitted { get; set; }
            public long Checks { get; set; }
            public long Exact { get; set; }
            public double GpuMs { get; set; }

            void System.Text.Json.Serialization.IJsonOnDeserialized.OnDeserialized()
            {
                // Older checkpoints can lack the ranks used by classification.
                for (int i = 0; i < Archive.Length; i++)
                    if (Archive[i].ResidualRanks is not { Length: 3 })
                        Archive[i] = Inspect(Archive[i].Factors, Archive[i].Errors, Archive[i].Defects, P);
                Archive = Survivors(this, Archive);
                for (int i = 0; i < Pending.Count; i++)
                    if (Pending[i].ResidualRanks is not { Length: 3 })
                        Pending[i] = Inspect(Pending[i].Factors, Pending[i].Errors, [], P);
            }
        }

        internal Population[] pools =
            [new(3, 47), new(3, 46), new(5, 47), new(5, 46), new(101, 47), new(101, 46), new(7, 47), new(7, 46)];

        // The checkpoint serializer sees only complete batches. Normal
        // scheduling reads kernel time without waiting for the CPU selector.
        public Population[] Pools
        {
            get
            {
                lock (gate)
                {
                    FinishSelection();
                    return pools;
                }
            }
            set
            {
                lock (gate)
                {
                    FinishSelection();
                    Discard();
                    foreach (var stage in ahead)
                        Cancel(stage);
                    completed.Clear();
                    // Old checkpoints have six populations. Generate() cold starts
                    // missing banks on demand, including already seeded campaigns.
                    pools = value.Any(s => s.P == 7) ? value : [.. value, new(7, 47), new(7, 46)];
                }
            }
        }

        [System.Text.Json.Serialization.JsonIgnore]
        public double KernelMs { get { lock (gate) return pools.Sum(s => s.GpuMs) + (selecting?.GpuMs ?? 0); } }

        public LiveDefect() { }

        internal Population Pool(int p, int rank)
        {
            if (p is not (3 or 5 or 7 or 101))
                throw new ArgumentOutOfRangeException(nameof(p));
            if (rank is not (46 or 47))
                throw new ArgumentOutOfRangeException(nameof(rank));
            var pool = pools.Single(s => s.P == p && s.Rank == rank);
            if (selecting?.Pool == pool)
                FinishSelection();
            return pool;
        }

        public object Summary()
        {
            lock (gate)
                return PoolSummary();
        }

        private object PoolSummary() => Pools.Select(s => new
        {
            s.P,
            s.Rank,
            s.Steps,
            s.Proposals,
            Orientations = 3 * s.Proposals,
            s.GpuMs,
            s.Seeds,
            s.Offers,
            Pending = s.Pending.Count,
            Size = s.Archive.Length,
            s.Recodes,
            s.PairMoves,
            s.SupportMoves,
            s.Crossovers,
            s.Duplicates,
            s.Admitted,
            s.Checks,
            s.Exact,
            s.JointTrials,
            s.Joint4,
            s.Joint5,
            s.Joint6,
            s.JointGains,
            s.Directed,
            s.Replayed,
            s.Novel,
            s.TransitionGains,
            s.TransitionEscapes,
            s.TransitionBests,
            Learning = TransitionSummary(s),
            Nonlinear = new { s.Witnesses, s.NonlinearTrials, s.WitnessCleared, s.NonlinearGains, s.NonlinearEscapes },
            Windows = new
            {
                s.WindowTrials,
                s.WindowBridges,
                s.WindowPasses,
                s.WindowConflicts,
                s.WindowExchanges,
                s.WindowGains,
                s.WindowResumes,
                PartialErrors = s.Partial?.State.Errors,
                s.WindowScored,
                s.WindowKept,
                s.WindowExact
            },
            Exploration = new
            {
                Scouts = s.Scouts.Length,
                Pairs = s.Complements.Length,
                s.UphillAdmissions,
                s.ScoutReturns,
                s.MultiRepairs,
                s.EquationsFixed,
                s.PairsStored,
                s.Recombined,
                s.CrossMixes,
                s.Canceled
            },
            s.WalkSamples,
            s.WalkInvalid,
            s.WalkRepeats,
            s.WalkFull,
            s.WalkDeletions,
            s.WalkEscapes,
            s.WalkSeedDuplicates,
            s.BoxMoves,
            s.TripleBoxes,
            s.CrossoverBoxes,
            s.CircuitTrials,
            s.CircuitClosures,
            s.CircuitProjections,
            s.RewriteChildren,
            s.TrapBypasses,
            RankOneResiduals = s.Archive.Count(e => e.Trap),
            s.IslandGains,
            s.ClusterSkips,
            s.WidthTrials,
            s.WidthRejected,
            s.CachedCuts,
            s.EscapeWindows,
            s.SketchHits,
            s.BundleTrials,
            s.BundleClears,
            s.StartNames,
            StartErrors = s.Starts.Select(e => e.Errors),
            s.GaugeDuplicates,
            s.RepeatedSupports,
            s.IndependentTrials,
            s.IndependentWindows,
            Starts = s.Starts.Length,
            Thin = s.Archive.Count(e => e.Demoted && !e.Trap),
            BestNontrivialErrors = s.Archive.Where(e => !e.Demoted).Min(e => (int?)e.Errors),
            BestErrors = s.Archive.FirstOrDefault()?.Errors,
            BestDefects = s.Archive.FirstOrDefault()?.Defects,
            ResidualRanks = s.Archive.FirstOrDefault()?.ResidualRanks,
            LegMinima = Enumerable.Range(0, 3).Select(a => s.Projection.Concat(s.Archive).Min(e => (int?)e.Defects[a])).ToArray(),
            BestSum = s.Projection.Concat(s.Archive).Min(e => (int?)e.Total)
        }).ToArray();

        public int[]? BestTernary()
        {
            lock (gate)
            {
                var s = Pool(3, 47);
                var best = s.Archive.Concat(s.Pending).MinBy(e => e.Errors);
                return best == null ? null : Expand(best.Factors);
            }
        }

        public void Offer(int[] x)
        {
            lock (gate)
            {
                AddSeed(x, 3);
                Pool(3, x.Length / Width).Offers++;
            }
        }

        public void Seed(int[] x, int p)
        {
            lock (gate)
                AddSeed(x, p);
        }

        private void AddSeed(int[] x, int p)
        {
            if (x.Length % Width != 0)
                throw new ArgumentException("Incomplete product", nameof(x));
            var s = Pool(p, x.Length / Width);
            var values = Array.ConvertAll(x, v => Mod(v, p));
            if (!HasProducts(values))
                throw new ArgumentException("Zero factor", nameof(x));
            byte[] f = Pack(values);
            if (s.Pending.Concat(s.Archive).Any(e => e.Factors.AsSpan().SequenceEqual(f)))
                return;
            s.Pending.Add(Inspect(f, null, [], p));
            s.Seeds++;
        }

        internal static byte[] Pack(int[] x) => Array.ConvertAll(x, v => checked((byte)v));
        internal static int[] Expand(byte[] x)
        {
            int[] expanded = GC.AllocateUninitializedArray<int>(x.Length);
            ExpandInto(x, expanded);
            return expanded;
        }

        private static void ExpandInto(ReadOnlySpan<byte> packed, Span<int> expanded)
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(expanded.Length, packed.Length);
            for (int i = 0; i < packed.Length; i++)
                expanded[i] = packed[i];
        }

        internal static int[] Sparse(int[] residual) => Sparse(residual.AsSpan());

        private static int[] Sparse(ReadOnlySpan<int> residual)
        {
            var support = new int[residual.Length - residual.Count(0)];
            WriteSupport(residual, support);
            return support;
        }

        private static void WriteSupport(ReadOnlySpan<int> residual, Span<int> support)
        {
            int j = 0;
            for (int i = 0; i < residual.Length; i++)
            {
                if (residual[i] == 0)
                {
                    int skip = residual[i..].IndexOfAnyExcept(0);
                    if (skip < 0)
                        break;
                    i += skip;
                }
                support[j++] = (i << 8) | residual[i];
            }
        }

        // Only the compact support survives admission. Release the contraction
        // workspace before computing the three flattening ranks.
        private static int[] InspectSupport(byte[] f, int p)
        {
            for (int a = 0; a < f.Length; a += 16)
                if (!f.AsSpan(a, 16).ContainsAnyExcept((byte)0))
                    throw new InvalidDataException("Zero product on admission");
            Span<int> expanded = f.Length <= 64 * Width ? stackalloc int[f.Length] : new int[f.Length];
            Span<int> residual = stackalloc int[4096];
            ExpandInto(f, expanded);
            FieldResidual(expanded, p, residual);
            return Sparse(residual);
        }

        internal static Entry Inspect(byte[] f, int? errors, int[] defects, int p)
        {
            int[] support = InspectSupport(f, p);
            if (errors.HasValue && support.Length != errors)
                throw new InvalidDataException("Discovery Hamming mismatch");

            int[] ranks = new int[3];
            FlatteningRanks(support, p, ranks);
            for (int a = 0; a < defects.Length; a++)
                if (defects[a] > ranks[a])
                    throw new InvalidDataException("Defect exceeds residual rank");
            return new(f, support.Length, defects, support, ranks);
        }

        // Sparse trials have few occupied columns. Removing empty columns
        // preserves the ranks and avoids scanning three full flattenings.
        internal static void FlatteningRanks(ReadOnlySpan<int> support, int p, Span<int> ranks)
        {
            ranks.Clear();
            if (support.IsEmpty)
                return;
            int stride = Math.Min(256, support.Length);
            Span<int> rows = stackalloc int[4096];
            Span<int> pivots = stackalloc int[256];
            Span<int> columns = stackalloc int[256];
            int[] inverse = InverseFor(p);
            for (int a = 0; a < 3; a++)
            {
                rows[..(16 * stride)].Clear();
                pivots.Fill(-1);
                columns.Fill(-1);
                int width = 0;
                foreach (int item in support)
                {
                    int id = item >> 8;
                    int rotated = a == 0 ? id : a == 1 ? (id << 4 & 4095) | id >> 8 : (id << 8 & 4095) | id >> 4;
                    ref int column = ref columns[rotated & 255];
                    if (column < 0)
                        column = width++;
                    rows[(rotated >> 8) * stride + column] = item & 255;
                }
                for (int i = 0; i < 16 * stride; i += stride)
                {
                    for (int j = 0; j < width; j++)
                    {
                        int v = rows[i + j];
                        if (v == 0)
                            continue;
                        int b = pivots[j];
                        if (b < 0)
                        {
                            int inv = inverse[v];
                            for (int k = j + 1; k < width; k++)
                                rows[i + k] = rows[i + k] * inv % p;
                            pivots[j] = i;
                            ranks[a]++;
                            break;
                        }
                        for (int k = j + 1; k < width; k++)
                            rows[i + k] = (rows[i + k] + (p - v) * rows[b + k]) % p;
                    }
                }
            }
        }

        internal ProposalBuffer foreground = new();
        internal ProposalBuffer background = new();
        internal ProposalBuffer spare = new();

        internal static int Prepare(Population s, int count, Random rng, ProposalBuffer buffer, Batch? job)
        {
            int pending = Math.Min(count, s.Pending.Count);
            buffer.EnsureCapacity(count);
            buffer.Plan = TransitionPlan.Create(s);
            var parents = DiverseParents(s);
            var rewrites = new List<Entry>();
            if (count > pending)
            {
                Entry source = s.Archive.Length > 0 && s.Steps % 4 == 0
                    ? s.Archive[0] : Parent(s, parents, rng);
                if (s.P == 7 && s.Steps % 16 == 0)
                {
                    var near = CoupledParents(s);
                    if (near.Length != 0)
                    {
                        var parent = near[(int)(s.Steps / 16 % near.Length)];
                        if (Nonlinear(s, parent, rng) is { } child)
                        {
                            rewrites.Add(child);
                            int origin = Array.IndexOf(s.Starts, parent);
                            if (origin >= 0)
                                ImproveStart(s, origin, child);
                            if (child.Errors < parent.Errors)
                                s.NonlinearGains++;
                            else
                            {
                                s.NonlinearEscapes++;
                                s.Scouts = [.. s.Scouts.TakeLast(Exploration.ScoutLimit - 1), new(child, 1, s.Steps)];
                            }
                        }
                    }
                }
                if (count > pending + rewrites.Count)
                    Rewrites(s, source, rng, rewrites, Math.Min(32, count - pending));
            }
            buffer.Search = Exploration.Create(s, pending + rewrites.Count, count);
            if (count < 2048)
                Generate(s, parents, rewrites, pending, 0, count, rng, buffer, job);
            else
            {
                // Fixed ranges and independent RNGs keep proposals deterministic.
                // Workers share immutable parents and own their move counters.
                const int workers = 4;
                int seed = rng.Next();
                var local = new Population[workers];
                Parallel.For(0, workers, w =>
                {
                    var bank = local[w] = new(s.P, s.Rank) { Archive = s.Archive, Pending = s.Pending, Starts = s.Starts, Projection = s.Projection };
                    Generate(bank, parents, rewrites, pending, count * w / workers, count * (w + 1) / workers,
                        new Random(unchecked(seed + 1640531527 * w)), buffer, job);
                });
                foreach (var bank in local)
                    Credit(s, bank);
            }
            return pending;
        }

        private static void Generate(Population s, Entry[] parents, List<Entry> rewrites, int pending,
            int begin, int end, Random rng, ProposalBuffer buffer, Batch? job)
        {
            int size = s.Rank * Width;
            var input = buffer.Input;
            for (int i = begin; i < end; i++)
            {
                if ((i & 63) == 0 && job is { Discarded: true })
                    return;
                int lane = i - pending - rewrites.Count;
                var dst = input.Slice(i * size, size);
                buffer.Trials[i] = default;
                buffer.Islands[i] = -1;
                if (i < pending)
                    s.Pending[i].Factors.CopyTo(dst);
                else if (lane < 0)
                    rewrites[i - pending].Factors.CopyTo(dst);
                else if (!(buffer.Search?.Generate(i, dst, rng) ?? false) &&
                    ((lane & 127) != 13 || buffer.Plan is not { } plan ||
                    !Direct(plan, s, dst, rng, out buffer.Trials[i])))
                    Evolve(s, parents, rewrites, dst, lane, rng, ref buffer.Islands[i]);

                if (buffer.Search?.Island(i) is int origin && origin >= 0)
                    buffer.Islands[i] = origin;
                buffer.Hashes[i] = FactorComparer.Hash(dst);
            }
            GC.KeepAlive(buffer);
        }

        private static int[] Complete(Entry e, int p, Random rng)
        {
            int[] x = Expand(e.Factors);
            if (e.Errors != 0)
            {
                int axis = Array.IndexOf(e.Defects, 0);
                if (axis < 0 || RankSpanProjection.Axis(x, p, axis, rng) != 0)
                    throw new InvalidDataException("Unconfirmed zero defect");
                if (!HasProducts(x))
                    x = FillProducts(x, p);
            }
            if (!HasProducts(x) || FieldResidual(x, p).AsSpan().ContainsAnyExcept(0))
                throw new InvalidDataException("Discovery identity failed full modular validation");
            return x;
        }

        internal readonly record struct Score(int Id, int Errors, int A, int B, int C, int Tie)
        {
            internal int Minimum => Math.Min(A, Math.Min(B, C));
            internal int Total => A + B + C;
        }

        // Compare the full factor bytes on a hash collision. Negative ids address
        // the immutable archive, nonnegative ids address the current input.
        internal sealed class FactorComparer(ProposalBuffer buffer) : IEqualityComparer<int>
        {
            public Population Bank = null!;
            public ReadOnlySpan<byte> Get(int i) => i < 0 ? Bank.Archive[~i].Factors :
                buffer.Input.Slice(i * Bank.Rank * Width, Bank.Rank * Width);
            public bool Equals(int x, int y) => Get(x).SequenceEqual(Get(y));
            public int GetHashCode(int id) => id < 0 ? Hash(Get(id)) : buffer.Hashes[id];
            internal static int Hash(ReadOnlySpan<byte> bytes)
            {
                var hash = Vector256<uint>.Zero;
                var multiplier = Vector256.Create(16777619u);
                foreach (var block in MemoryMarshal.Cast<byte, Vector256<uint>>(bytes))
                    hash = (hash ^ block) * multiplier;
                if (bytes.Length % 32 != 0)
                    hash ^= MemoryMarshal.Read<Vector256<uint>>(bytes[^32..]);
                return hash.GetHashCode();
            }
        }


        private static void Insert(Span<Score> top, Score next, int axis)
        {
            static int Key(Score v, int axis) => axis switch
            {
                0 => v.A * 4097 + v.Errors,
                1 => v.B * 4097 + v.Errors,
                2 => v.C * 4097 + v.Errors,
                3 => v.Errors * 49 + v.Total,
                _ => v.Tie
            };
            int key = Key(next, axis);
            for (int j = top.Length - 1; j >= 0; j--)
            {
                var old = top[j];
                if (old.Errors >= 0 && (Key(old, axis) < key || Key(old, axis) == key && old.Tie <= next.Tie))
                    break;
                if (j + 1 < top.Length)
                    top[j + 1] = old;
                top[j] = next;
            }
        }

        internal static int[]? Select(ProposalBuffer buffer, Population s, int count, Random rng)
        {
            var scores = buffer.Scores;
            var comparer = buffer.Comparer;
            var seen = buffer.Seen;
            seen.Clear();
            comparer.Bank = s;
            seen.EnsureCapacity(count + s.Archive.Length);
            // One winner per possible defect suffices to reconstruct both fronts.
            const int sum = 17, hamming = sum + 49, legs = hamming + 8, fresh = legs + 12, diverse = fresh + 6;
            const int directed = diverse + 4;
            Span<Score> bins = stackalloc Score[directed + 2];
            bins.Fill(new(0, -1, 0, 0, 0, 0));
            int[]? hit = null;
            var winners = new Score?[s.Starts.Length];
            int ceiling = Math.Min(SupportLimit, (s.Archive.FirstOrDefault(e => !e.Demoted)?.Errors ?? 48) + 16);
            for (int i = -s.Archive.Length; i < count; i++)
            {
                Score v;
                if (i < 0)
                {
                    var e = s.Archive[~i];
                    v = new(i, e.Errors, e.Defects[0], e.Defects[1], e.Defects[2], rng.Next());
                }
                else
                {
                    int a = scores[3 * i], b = scores[3 * i + 1], c = scores[3 * i + 2];
                    int errors = a >> 5;
                    v = new(i, errors, a & 31, b & 31, c & 31, rng.Next());
                    if ((uint)errors > 4096 || b >> 5 != errors || c >> 5 != errors ||
                        Math.Max(v.A, Math.Max(v.B, v.C)) > Math.Min(16, errors))
                        throw new InvalidDataException("Inconsistent discovery scores");
                    if (v.Minimum == 0 && hit == null)
                        hit = Complete(new(comparer.Get(i).ToArray(), errors, [v.A, v.B, v.C], [], []), s.P, rng);
                }
                // Track protected lineages before global deduplication and binning.
                int island = i < 0 ? -1 : buffer.Islands[i];
                if (island >= 0 && v.Errors < (winners[island]?.Errors ?? s.Starts[island].Errors))
                    winners[island] = v;
                if (!seen.Add(i))
                {
                    s.Duplicates++;
                    continue;
                }
                if (i >= 0)
                    buffer.Search?.Observe(v);
                Insert(bins.Slice(v.Minimum, 1), v, 3);
                Insert(bins.Slice(sum + v.Total, 1), v, 3);
                Insert(bins.Slice(hamming, 8), v, 3);
                for (int axis = 0; axis < 3; axis++)
                    Insert(bins.Slice(legs + 4 * axis, 4), v, axis);
                if (i >= 0 && v.Errors <= ceiling)
                    Insert(bins.Slice(fresh, 6), v, 3);
                // A projected defect above one certifies a nontrivial residual.
                if (v.A > 1 || v.B > 1 || v.C > 1)
                    Insert(bins.Slice(diverse, 4), v, 3);
                if (i >= 0 && buffer.Trials[i].Size != 0)
                    Learn(buffer.Plan!, s, buffer.Trials[i], v, bins[directed..]);
            }

            var next = new List<Entry>();
            var kept = new HashSet<int>();
            int best = int.MaxValue;
            for (int j = 0; j < bins.Length; j++)
            {
                if (j == sum)
                    best = int.MaxValue;
                var v = bins[j];
                if (v.Errors < 0)
                    continue;
                if (j < hamming)
                {
                    if (v.Errors >= best)
                        continue;
                    best = v.Errors;
                }
                if (!kept.Add(v.Id))
                    continue;
                if (v.Id < 0)
                    next.Add(s.Archive[~v.Id]);
                else
                {
                    var child = Inspect(comparer.Get(v.Id).ToArray(), v.Errors, [v.A, v.B, v.C], s.P);
                    var trial = buffer.Trials[v.Id];
                    if (trial.Size != 0 && trial.Edge.To != Classify(child))
                        throw new InvalidDataException("Residual transition mismatch");
                    next.Add(child);
                    s.Admitted++;
                    s.Checks++;
                }
            }
            var alternate = s.Archive.FirstOrDefault(e => !e.Demoted);
            if (alternate != null && !next.Any(e => !e.Demoted && e.Errors <= alternate.Errors))
                next.Add(alternate);
            buffer.Search?.Finish(s, comparer, next);
            if (buffer.Plan is { } plan)
                s.Transitions = plan.Finish(s.Steps);
            // Backfill from the last generation when gauge copies win several bins.
            if (s.P == 7)
            {
                var donors = s.Projection.Concat(next).Concat(s.Archive).ToArray();
                s.Projection = Enumerable.Range(0, 4).Select(a =>
                    donors.MinBy(e => (a == 3 ? e.Total : e.Defects[a], e.Errors))!).Distinct().ToArray();
            }
            s.Archive = Survivors(s, next.Concat(s.Archive).Distinct());
            for (int k = 0; k < winners.Length; k++)
                if (winners[k] is { } w)
                    ImproveStart(s, k, Inspect(comparer.Get(w.Id).ToArray(), w.Errors, [w.A, w.B, w.C], s.P));
            // Compute the next sketch on the selector task, before its
            // scheduled batch. Unchanged entries reuse their exact basis.
            if (s.P == 7 && (s.Steps + 1) % 16 == 0)
            {
                var near = CoupledParents(s);
                if (near.Length > 0)
                    _ = Cached(near[(int)((s.Steps + 1) / 16 % near.Length)]).Value;
            }
            return hit;
        }

        private static Entry[] CoupledParents(Population s) => s.Starts.Concat(s.Archive)
            .Where(e => e.Errors is >= 2 and <= 20 && !e.Trap).Distinct().ToArray();

        internal static Entry Parent(Population s, Entry[] parents, Random rng)
        {
            var pick = s.Archive.Length == 0 || s.Pending.Count > 0 && rng.Next(4) == 0
                ? s.Pending[rng.Next(s.Pending.Count)]
                : s.Archive[rng.Next(4) == 0 ? 0 : rng.Next(s.Archive.Length)];
            if (parents.Length == 0 || rng.Next(16) == 0)
                return pick;
            if (!pick.Demoted && (rng.Next(2) == 0 || parents.Contains(pick)))
                return pick;
            s.TrapBypasses++;
            return parents[rng.Next(4) == 0 ? 0 : rng.Next(parents.Length)];
        }

        // Axis recodes the expanded factors in place. Each worker copies the
        // result into its proposal slot before reusing this scratch array.
        [ThreadStatic] private static int[]? projectionScratch;

        internal static void Evolve(Population s, Entry[] parents, List<Entry> rewrites, Span<byte> f, int lane, Random rng, ref int island)
        {
            var parent = Parent(s, parents, rng);
            if (s.Starts.Length > 0 && lane % 16 == 11)
            {
                island = rng.Next(s.Starts.Length);
                parent = s.Starts[island];
                s.IndependentTrials++;
            }
            int p = s.P;
            // Keep the six whole-leg recodes. Spread joint solves across the
            // workers, using the current parent only while its support is valid.
            int offset = (lane - 8) & 511;
            if (offset < 3 && parent.Support.Length > 0)
            {
                s.JointTrials++;
                if (JointRecode(parent, f, p, 4 + offset, rng, out int errors))
                {
                    if (offset == 0)
                        s.Joint4++;
                    else if (offset == 1)
                        s.Joint5++;
                    else
                        s.Joint6++;
                    if (errors < parent.Errors)
                        s.JointGains++;
                    return;
                }
            }
            if (lane < 6)
            {
                int axis = lane % 3;
                if (lane < 3 && s.Archive.Length != 0)
                    parent = s.Projection.Concat(s.Archive).MinBy(e => e.Defects[axis])!;
                int[]? x = projectionScratch;
                if (x == null || x.Length != parent.Factors.Length)
                    x = projectionScratch = new int[parent.Factors.Length];
                ExpandInto(parent.Factors, x);
                int d = RankSpanProjection.Axis(x, p, axis, rng);
                if (parent.Defects.Length != 0)
                {
                    if (d != parent.Defects[axis])
                        throw new InvalidDataException("Discovery leg mismatch");
                    s.Checks++;
                }
                s.Recodes++;
                if (HasProducts(x))
                {
                    for (int i = 0; i < x.Length; i++)
                        f[i] = (byte)x[i];
                    if (!f.SequenceEqual(parent.Factors))
                        return;
                }
            }
            else if (rewrites.Count > 0 && lane % 4 == 0)
            {
                parent = rewrites[rng.Next(rewrites.Count)];
                s.RewriteChildren++;
            }
            parent.Factors.CopyTo(f);
            if (lane % 5 == 0 && parent.Support.Length != 0 &&
                Pair(f, parent.Support[rng.Next(parent.Support.Length)], p, rng))
            {
                s.PairMoves++;
                return;
            }

            int leg = 16 * rng.Next(3), a = Width * rng.Next(s.Rank) + leg;
            int b = (a + Width * rng.Next(1, s.Rank)) % f.Length;
            // Even a parent without a box can acquire one by copying a leg.
            // Only the crossover changes the tensor. Count these separately
            // from exact exchanges on the original parent.
            if (lane % 16 == 7 && !f.Slice(a, 16).SequenceEqual(f.Slice(b, 16)))
            {
                f.Slice(a, 16).CopyTo(f.Slice(b, 16));
                if (Shear(f, a - leg, b - leg, leg / 16, 1, p, rng.Next(1, p)))
                {
                    s.Crossovers++;
                    s.CrossoverBoxes++;
                    return;
                }
                parent.Factors.CopyTo(f);
            }
            int delta = rng.Next(2) == 0 ? 1 : p - 1;
            switch (rng.Next(7))
            {
                case 0:
                case 1:
                    var donor = Parent(s, parents, rng);
                    int width = rng.Next(2) == 0 ? Width : 16;
                    if (width == Width)
                    {
                        a -= leg;
                        b -= leg;
                    }
                    int source = rng.Next(2) == 0 ? a : b;
                    if (!donor.Factors.AsSpan(source, width).SequenceEqual(f.Slice(a, width)))
                    {
                        donor.Factors.AsSpan(source, width).CopyTo(f.Slice(a));
                        s.Crossovers++;
                        return;
                    }
                    break;
                case 2:
                    for (int i = 0; i < 16; i++)
                        f[a + i] = (byte)((f[a + i] + delta * f[b + i]) % p);
                    if (f.Slice(a, 16).ContainsAnyExcept((byte)0))
                        return;
                    parent.Factors.AsSpan(a, 16).CopyTo(f.Slice(a));
                    break;
                case 3:
                    int pos = a + rng.Next(16);
                    byte old = f[pos];
                    f[pos] = (byte)((old + delta) % p);
                    if (f.Slice(a, 16).ContainsAnyExcept((byte)0))
                        return;
                    f[pos] = old;
                    break;
            }
            // Insert, delete or move support, including in one-sparse factors.
            Span<byte> row = f.Slice(a, 16);
            int index = rng.Next(16);
            if (row[index] == 0)
                row[index] = (byte)delta;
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
        private static bool Pair(Span<byte> f, int packed, int p, Random rng)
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
                    if (f[y + c] == 0)
                        continue;
                    int u = rng.Next(1, p);
                    if (f[y + a] == 0 && f[y + b] == 0)
                    {
                        f[y + a] = (byte)u;
                        f[y + b] = (byte)(error * Reciprocal(u * f[y + c] % p, p) % p);
                        return true;
                    }
                    if (f[y + b] == 0)
                        continue;
                    int x = (y + Width * rng.Next(1, rank)) % f.Length;
                    int v = Mod(error - u * f[x + b] * f[x + c], p) * Reciprocal(f[y + b] * f[y + c] % p, p) % p;
                    if (v == 0 || f[x + a] + u == p || f[y + a] + v == p)
                        continue;
                    f[x + a] = (byte)((f[x + a] + u) % p);
                    f[y + a] = (byte)((f[y + a] + v) % p);
                    return true;
                }
            }
            return false;
        }
    }
}
