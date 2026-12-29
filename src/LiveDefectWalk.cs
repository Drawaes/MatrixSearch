using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveDefect
    {
        private const int WalkHistory = 32;
        internal const int WalkPendingLimit = 48;
        internal long unsupportedWalks;

        // Input is an exact odd-field walk of 48 products in ABC order. Leave
        // the caller's array and any already-dispatched batch untouched.
        public void FromWalk(int p, int[] factors)
        {
            lock (gate)
            {
                if (p is not (3 or 5 or 7 or 101))
                {
                    unsupportedWalks++;
                    return;
                }
                var s = Pool(p, 47);
                s.WalkSamples++;
                if (factors is not { Length: 48 * Width } ||
                    factors.AsSpan().ContainsAnyExceptInRange(0, p - 1) || !HasProducts(factors))
                {
                    s.WalkInvalid++;
                    return;
                }
                byte[] canonical = CanonicalProducts(Pack(factors), p);
                if (s.RecentWalks.Any(x => x.AsSpan().SequenceEqual(canonical)))
                {
                    s.WalkRepeats++;
                    return;
                }
                // All inputs are residues at most 100, so the unreduced
                // 48-product sum fits in Int32.
                if (GridResidual(factors, 1).Any(v => v % p != 0))
                {
                    s.WalkInvalid++;
                    return;
                }
                // Never evict pending seeds. A full queue can retry this walk.
                if (s.Pending.Count > WalkPendingLimit - 6)
                {
                    s.WalkFull++;
                    return;
                }
                if (s.RecentWalks.Count >= WalkHistory)
                    s.RecentWalks.Dequeue();
                s.RecentWalks.Enqueue(canonical);

                Span<int> drop = stackalloc int[3];
                ChooseDeletions(s, canonical, drop);
                var rng = new Random(unchecked((int)(s.WalkSamples * 1640531527 + p)));
                for (int i = 0; i < drop.Length; i++)
                {
                    int offset = drop[i] * Width;
                    var f = new byte[47 * Width];
                    canonical.AsSpan(0, offset).CopyTo(f);
                    canonical.AsSpan(offset + Width).CopyTo(f.AsSpan(offset));
                    var deletion = DeletedProduct(f, canonical.AsSpan(offset, Width), p);

                    // A deletion alone is a known trap. Pair it with a genuine
                    // multi-product escape, checked independently of the solver.
                    var escape = new byte[f.Length];
                    for (int trial = 0; trial <= 4; trial++)
                    {
                        Entry candidate;
                        if (trial < 4)
                        {
                            if (!JointRecode(deletion, escape, p, 4 + i, rng, out int errors))
                                continue;
                            candidate = Inspect(escape, errors, [], p);
                        }
                        else
                        {
                            // An isolated pivot can be invisible to every remaining
                            // pair. Diversify several products away from the pivot.
                            f.CopyTo(escape, 0);
                            int start = rng.Next(47);
                            for (int j = 0; j < 4 + i; j++)
                            {
                                int leg = (start + j) % 47 * Width + (j % 3) * 16;
                                int pos = leg + rng.Next(16);
                                escape[pos] = (byte)(escape[pos] % (p - 1) + 1);
                            }
                            candidate = Inspect(escape, null, [], p);
                        }
                        if (candidate.Trap || !QueueWalkSeed(s, candidate))
                            continue;
                        s.WalkEscapes++;
                        break;
                    }
                    if (QueueWalkSeed(s, deletion))
                        s.WalkDeletions++;
                }
            }
        }

        // The full walk was verified before deletion. Its missing product
        // is exactly the residual, with three nonzero rank-one flattenings.
        private static Entry DeletedProduct(byte[] factors, ReadOnlySpan<byte> term, int p)
        {
            int size = 1;
            for (int i = 0; i < Width; i += 16)
                size *= 16 - term.Slice(i, 16).Count((byte)0);
            int[] support = new int[size];
            int n = 0;
            for (int i = 0; i < 16; i++)
            {
                if (term[i] == 0)
                    continue;
                for (int j = 0; j < 16; j++)
                {
                    int ab = term[i] * term[16 + j];
                    if (ab == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                        if (term[32 + k] != 0)
                            support[n++] = ((256 * i + 16 * j + k) << 8) | (ab * term[32 + k] % p);
                }
            }
            return new(factors, size, [], support, [1, 1, 1]);
        }

        internal static bool QueueWalkSeed(Population s, Entry candidate)
        {
            // Equal schemes have equal residuals. Compute a normalized key
            // only for possible matches, including ordinary SAT/catalog seeds.
            byte[]? key = null;
            foreach (var other in s.Pending.Concat(s.Archive))
            {
                if (!other.Support.AsSpan().SequenceEqual(candidate.Support))
                    continue;
                key ??= CanonicalProducts(candidate.Factors, s.P);
                if (!CanonicalProducts(other.Factors, s.P).AsSpan().SequenceEqual(key))
                    continue;
                s.WalkSeedDuplicates++;
                return false;
            }
            s.Pending.Add(candidate);
            s.Seeds++;
            return true;
        }

        // Keep the scalar in C after making A and B monic. Sorting removes
        // dependence on slot order and preserves term multiplicities.
        internal static byte[] CanonicalProducts(byte[] factors, int p)
        {
            var f = (byte[])factors.Clone();
            int[] inv = InverseFor(p);
            for (int t = 0; t < f.Length; t += Width)
            {
                int weight = 1;
                for (int axis = 0; axis < 2; axis++)
                {
                    var v = f.AsSpan(t + 16 * axis, 16);
                    int scale = v[v.IndexOfAnyExcept((byte)0)];
                    weight = weight * scale % p;
                    for (int i = 0; i < v.Length; i++)
                        v[i] = (byte)(v[i] * inv[scale] % p);
                }
                for (int i = t + 32; i < t + Width; i++)
                    f[i] = (byte)(f[i] * weight % p);
            }
            Span<int> order = stackalloc int[f.Length / Width];
            for (int i = 0; i < order.Length; i++)
                order[i] = Width * i;
            order.Sort((a, b) => f.AsSpan(a, Width).SequenceCompareTo(f.AsSpan(b, Width)));
            var sorted = new byte[f.Length];
            for (int i = 0; i < order.Length; i++)
                f.AsSpan(order[i], Width).CopyTo(sorted.AsSpan(i * Width));
            return sorted;
        }

        private static int Volume(ulong mask) =>
            BitOperations.PopCount(mask & 65535) * BitOperations.PopCount((mask >> 16) & 65535) *
            BitOperations.PopCount(mask >> 32);

        // A rank-one support is the Cartesian product of its three projections.
        // Avoid revisiting the same omissions across closely related walks.
        internal static ulong TrapMask(Entry e)
        {
            ulong mask = 0;
            foreach (int packed in e.Support)
            {
                int id = packed >> 8;
                mask |= 1UL << (id >> 8) | 1UL << (16 + ((id >> 4) & 15)) | 1UL << (32 + (id & 15));
            }
            return mask;
        }

        // Start with a sparse unseen deletion, then maximize the minimum
        // Jaccard distance between omitted tensor supports, breaking ties by size.
        private static void ChooseDeletions(Population s, byte[] f, Span<int> drop)
        {
            var prior = s.Pending.Concat(s.Archive).Where(e => e.Trap).Select(TrapMask).ToHashSet();
            Span<ulong> masks = stackalloc ulong[48];
            Span<int> sizes = stackalloc int[48];
            for (int t = 0; t < masks.Length; t++)
            {
                ulong mask = 0;
                for (int j = 0; j < Width; j++)
                    if (f[t * Width + j] != 0)
                        mask |= 1UL << j;
                masks[t] = mask;
                sizes[t] = Volume(mask);
            }
            for (int h = 0; h < drop.Length; h++)
            {
                int pick = -1;
                double best = double.NegativeInfinity;
                for (int t = 0; t < masks.Length; t++)
                {
                    if (drop[..h].Contains(t))
                        continue;
                    double distance = 1;
                    foreach (int j in drop[..h])
                    {
                        int overlap = Volume(masks[t] & masks[j]);
                        distance = Math.Min(distance, 1 - (double)overlap / (sizes[t] + sizes[j] - overlap));
                    }
                    if (prior.Contains(masks[t]))
                        distance -= 2;
                    if (distance > best || distance == best && sizes[t] < sizes[pick])
                    {
                        best = distance;
                        pick = t;
                    }
                }
                drop[h] = pick;
            }
        }
    }
}
