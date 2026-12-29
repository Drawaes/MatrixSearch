using System.Diagnostics;

internal static partial class RankGpu
{
    internal sealed partial class LiveModularOrbit
    {
        internal sealed class Workspace(int batchSize = 4)
        {
            internal int BatchSize { get; } = batchSize;
            internal readonly int[] Order = new int[4096];
            private readonly int[] rows = new int[4096 * (16 * batchSize + 1)];

            internal int[] ClearRows(int columns)
            {
                Array.Clear(rows, 0, 4096 * (columns + 1));
                return rows;
            }
        }

        // Sparse Hamming scoring and projected moves adapted from Discovery/ModularCatalog.
        internal sealed class Search(Field field, Block[] blocks, Random rng, Workspace work)
        {
            private static readonly int[] Target = Formulas.Target(4);
            readonly int p = field.P;
            readonly int[] residual = new int[4096], sum = new int[4096], keys = new int[4096];
            readonly int[] votes = new int[field.P];
            // The free orbit is the largest. Keep trial vectors private so a
            // rejected draw cannot mutate a block shared with a previous leader.
            readonly int[] trial = new int[Width * field.Types[0].Size];
            readonly int[] winner = new int[Width * field.Types[0].Size];
            int count;
            internal int Errors, Tested, Moves, Rewrites, Solves, Joint, Batches, BatchWins, Flips;
            internal readonly Block[] B = blocks;

            // Accumulate only touched entries. All factor residues are nonnegative.
            void Expand(ReadOnlySpan<int> f)
            {
                for (int i = 0; i < count; i++)
                    sum[keys[i]] = 0;
                count = 0;
                for (int t = 0; t < f.Length; t += 48)
                    for (int a = 0; a < 16; a++)
                    {
                        if (f[t + a] == 0)
                            continue;
                        for (int b = 0; b < 16; b++)
                        {
                            int ab = f[t + a] * f[t + 16 + b];
                            if (ab == 0)
                                continue;
                            for (int c = 0; c < 16; c++)
                            {
                                int z = f[t + 32 + c];
                                if (z == 0)
                                    continue;
                                int i = a * 256 + b * 16 + c;
                                if (sum[i] == 0)
                                    keys[count++] = i;
                                sum[i] += ab * z;
                            }
                        }
                    }
            }

            void Change(Block block, bool remove) => Change(block.Factors, block.Weight, remove);

            void Change(int[] factors, int weight, bool remove)
            {
                Expand(factors);
                int w = remove ? weight : p - weight;
                for (int n = 0; n < count; n++)
                {
                    int i = keys[n];
                    if (residual[i] != 0)
                        Errors--;
                    residual[i] = (residual[i] + sum[i] % p * w) % p;
                    if (residual[i] != 0)
                        Errors++;
                }
            }

            internal void Start()
            {
                Target.CopyTo(residual, 0);
                Errors = 64;
                foreach (var b in B)
                    Change(b, false);
            }

            internal int[] Verify(int rank)
            {
                if (B.Sum(b => b.Factors.Length) != 48 * rank)
                    throw new InvalidDataException("Modular orbit rank mismatch");
                int[] x = new int[48 * rank];
                int offset = 0;
                foreach (var b in B)
                {
                    // A zero weight, zero leg or shortened orbit is allowed only
                    // at an exact endpoint. Replay the compact sum independently.
                    if (Errors != 0)
                        field.Check(b);
                    for (int i = 0; i < b.Factors.Length; i++)
                        x[offset++] = i % 48 < 16 ? b.Factors[i] * b.Weight % p : b.Factors[i];
                }
                if (Errors == 0)
                {
                    x = Compact(x);
                    if (x.Length == rank * 48)
                        foreach (var b in B)
                            field.Check(b);
                }
                if (x.Length == 0 || !HasProducts(x) ||
                    !FieldResidual(x, p).AsSpan().SequenceEqual(residual) || Errors != CountNonzero(residual))
                    throw new InvalidDataException("Modular orbit residual mismatch");
                return x;
            }

            // Normalize a pair of legs and add the remaining vectors. Repeat
            // in every mode because a merge can expose a new proportional pair.
            private int[] Compact(int[] x)
            {
                int previous;
                do
                {
                    previous = x.Length;
                    for (int a = 0; a < 3; a++)
                    {
                        var groups = new Dictionary<string, int[]>();
                        foreach (int[] t in x.Chunk(48))
                        {
                            int weight = 1;
                            Span<byte> key = new byte[32];
                            for (int j = 0; j < 2; j++)
                            {
                                var leg = t.AsSpan(16 * ((a + j + 1) % 3), 16);
                                int i = leg.IndexOfAnyExcept(0);
                                if (i < 0)
                                {
                                    weight = 0;
                                    break;
                                }
                                int pivot = leg[i];
                                weight = weight * pivot % p;
                                for (int h = 0; h < 16; h++)
                                {
                                    leg[h] = leg[h] * field.Inv[pivot] % p;
                                    key[16 * j + h] = (byte)leg[h];
                                }
                            }
                            if (weight == 0)
                                continue;
                            string id = Convert.ToHexString(key);
                            if (!groups.TryGetValue(id, out var target))
                            {
                                target = (int[])t.Clone();
                                Array.Clear(target, 16 * a, 16);
                                groups.Add(id, target);
                            }
                            for (int j = 16 * a; j < 16 * a + 16; j++)
                                target[j] = (target[j] + weight * t[j]) % p;
                        }
                        x = groups.Values.Where(t => t.AsSpan(16 * a, 16).ContainsAnyExcept(0))
                            .SelectMany(t => t).ToArray();
                    }
                } while (x.Length < previous);
                return x;
            }

            // Fit all nonzero orbit amplitudes by voting for the unique multiplier
            // that cancels each touched equation. The score counts all 4096 entries.
            (int score, int w) Score(ReadOnlySpan<int> f)
            {
                Tested++;
                Expand(f);
                Array.Clear(votes);
                int cost = Errors, best = 1;
                for (int n = 0; n < count; n++)
                {
                    int i = keys[n], a = sum[i] % p;
                    if (a == 0)
                        continue;
                    if (residual[i] == 0)
                        cost++;
                    else
                    {
                        int w = residual[i] * field.Inv[a] % p;
                        if (++votes[w] > votes[best])
                            best = w;
                    }
                }
                return (cost - votes[best], best);
            }

            internal void Move(int slot, int column, bool full = false)
            {
                Block old = B[slot], next = old;
                int best = Errors, weight = old.Weight;
                Change(old, true);
                if (Errors == 0)
                {
                    B[slot] = old with { Weight = 0 };
                    return;
                }
                bool accepted = false;
                void Try(ReadOnlySpan<int> candidate)
                {
                    var (e, w) = Score(candidate);
                    if (e > best || e == best && (full || rng.Next(8) != 0))
                        return;
                    best = e;
                    weight = w;
                    candidate.CopyTo(winner);
                    accepted = true;
                }
                var f = trial.AsSpan(0, old.Factors.Length);
                Try(old.Factors);
                if (column < 0)
                {
                    for (int j = 0; j < 6 && Errors > 0; j++)
                    {
                        int r = rng.Next(Errors), i = 0;
                        while (residual[i] == 0 || r-- > 0)
                            i++;
                        field.DrawInto(old.Id, rng, i, f);
                        Try(f);
                    }
                }
                else if (field.HasColumn(old.Id, column))
                {
                    int steps = full || p <= 11 ? p - 1 : 4;
                    for (int k = 1; k <= steps && best != 0; k++)
                    {
                        int a = steps == p - 1 ? k : k == 1 ? 1 : k == 2 ? p - 1 : rng.Next(1, p);
                        old.Factors.CopyTo(f);
                        field.AddColumn(f, old.Id, column, a);
                        if (field.Valid(f) || Score(f).score == 0)
                            Try(f);
                    }
                }
                if (accepted)
                {
                    var factors = winner.AsSpan(0, f.Length);
                    bool changed = !factors.SequenceEqual(old.Factors);
                    if (changed || weight != old.Weight)
                    {
                        next = new(old.Id, changed ? factors.ToArray() : old.Factors, weight);
                        Moves++;
                        if (column < 0)
                            Rewrites++;
                    }
                }
                B[slot] = next;
                Change(next, false);
                if (best != Errors)
                    throw new InvalidDataException("Modular orbit score mismatch");
            }

            // Solve for corrections to all weights simultaneously. Keep a maximal
            // independent row set in shuffled order. Free corrections default to 0.
            internal void Solve()
            {
                Solves++;
                int m = B.Length;
                int[] rows = work.ClearRows(m);
                for (int j = 0; j < m; j++)
                {
                    Expand(B[j].Factors);
                    for (int k = 0; k < count; k++)
                        rows[keys[k] * (m + 1) + j] = sum[keys[k]] % p;
                }
                Span<int> delta = stackalloc int[m];
                Eliminate(rows, delta);
                int before = Errors;
                bool zero = false;
                for (int j = 0; j < m; j++)
                {
                    if (delta[j] != 0)
                        Change(B[j].Factors, delta[j], false);
                    if ((B[j].Weight + delta[j]) % p == 0)
                        zero = true;
                }
                if (Errors < before && (!zero || Errors == 0))
                {
                    Joint++;
                    for (int j = 0; j < m; j++)
                        B[j] = B[j] with { Weight = (B[j].Weight + delta[j]) % p };
                }
                else
                    for (int j = 0; j < m; j++)
                        if (delta[j] != 0)
                            Change(B[j].Factors, delta[j], true);
            }

            void Eliminate(int[] rows, Span<int> delta)
            {
                int m = delta.Length;
                delta.Clear();
                int[] order = work.Order;
                for (int i = 0; i < order.Length; i++)
                    order[i] = i;
                rng.Shuffle(order);
                Span<int> pivots = stackalloc int[m];
                pivots.Fill(-1);
                int rank = 0;
                foreach (int i in order)
                {
                    int h = i * (m + 1);
                    if (!rows.AsSpan(h, m).ContainsAnyExcept(0))
                        continue;
                    rows[h + m] = residual[i];
                    for (int j = 0; j < m; j++)
                    {
                        int a = rows[h + j];
                        if (a == 0)
                            continue;
                        int u = pivots[j];
                        if (u < 0)
                        {
                            for (int k = j; k <= m; k++)
                                rows[h + k] = rows[h + k] * field.Inv[a] % p;
                            pivots[j] = h;
                            rank++;
                            break;
                        }
                        for (int k = j; k <= m; k++)
                            rows[h + k] = (rows[h + k] + (p - a) * rows[u + k]) % p;
                    }
                    if (rank == m)
                        break;
                }

                for (int j = m - 1; j >= 0; j--)
                {
                    int h = pivots[j];
                    if (h < 0)
                        continue;
                    int a = rows[h + m];
                    for (int k = j + 1; k < m; k++)
                        a += (p - rows[h + k]) * delta[k];
                    delta[j] = a % p;
                }
            }

            // Holding the other legs fixed gives a linear map even if each
            // representative's selected leg lands in different output legs.
            internal void Batch()
            {
                Span<int> slots = stackalloc int[B.Length];
                for (int j = 0; j < slots.Length; j++)
                    slots[j] = j;
                rng.Shuffle(slots);
                Span<(int Slot, int Column)> dirs = stackalloc (int, int)[16 * work.BatchSize];
                int used = 0, m = 0;
                foreach (int j in slots)
                {
                    int id = B[j].Id;
                    int[] legs = field.FixedLegs[id];
                    if (legs.Length == 0)
                        continue;
                    int leg = legs[rng.Next(legs.Length)];
                    for (int c = leg * 16; c < leg * 16 + 16; c++)
                        if (field.HasColumn(id, c))
                            dirs[m++] = (j, c);
                    if (++used == work.BatchSize)
                        break;
                }
                if (m == 0)
                    return;
                Batches++;
                int[] rows = work.ClearRows(m);
                for (int c = 0; c < m; c++)
                {
                    var (j, column) = dirs[c];
                    var b = B[j];
                    Expand(b.Factors);
                    for (int a = 0; a < count; a++)
                    {
                        int i = keys[a];
                        rows[i * (m + 1) + c] = (p - sum[i] % p) * b.Weight % p;
                    }
                    var next = trial.AsSpan(0, b.Factors.Length);
                    b.Factors.CopyTo(next);
                    field.AddColumn(next, b.Id, column, 1);
                    Expand(next);
                    for (int a = 0; a < count; a++)
                    {
                        int i = keys[a], k = i * (m + 1) + c;
                        rows[k] = (rows[k] + sum[i] % p * b.Weight) % p;
                    }
                }
                Span<int> delta = stackalloc int[m];
                Eliminate(rows, delta);
                if (!delta.ContainsAnyExcept(0))
                    return;

                // Directions for one slot share a writable copy of its factors.
                // Blocks outside the update keep their archived arrays.
                var candidate = (Block[])B.Clone();
                for (int c = 0; c < m; c++)
                {
                    if (delta[c] == 0)
                        continue;
                    var (j, column) = dirs[c];
                    if (ReferenceEquals(candidate[j], B[j]))
                        candidate[j] = B[j] with { Factors = (int[])B[j].Factors.Clone() };
                    field.AddColumn(candidate[j].Factors, B[j].Id, column, delta[c]);
                }
                int old = Errors;
                for (int j = 0; j < B.Length; j++)
                {
                    if (ReferenceEquals(candidate[j], B[j]))
                        continue;
                    Change(B[j], true);
                    Change(candidate[j], false);
                }
                if (Errors < old && (Errors == 0 || candidate.All(b => field.Valid(b.Factors))))
                {
                    BatchWins++;
                    candidate.CopyTo(B, 0);
                }
                else
                    Start();
            }

            // Align two free orbits at a proportional leg. The relative weight
            // enters the shear, then every coset receives the same tensor identity.
            internal void Flip()
            {
                int[] free = Enumerable.Range(0, B.Length).Where(i => B[i].Id == 0).ToArray();
                if (free.Length < 2)
                    return;
                rng.Shuffle(free);
                var other = new int[Width];
                for (int a = 0; a < free.Length; a++)
                    for (int b = a + 1; b < free.Length; b++)
                    {
                        Block x = B[free[a]], y = B[free[b]];
                        for (int t = 0; t < y.Factors.Length; t += 48)
                        {
                            var rep = y.Factors.AsSpan(t, 48);
                            for (int leg = 0; leg < 3; leg++)
                            {
                                int j = rep.Slice(16 * leg, 16).IndexOfAnyExcept(0) + 16 * leg;
                                if (x.Factors[j] == 0)
                                    continue;
                                rep.CopyTo(other);
                                int scale = Multiple(x.Factors, other, 16 * leg, p);
                                if (scale == 0)
                                    continue;
                                scale = scale * y.Weight * field.Inv[x.Weight] % p;
                                var (left, right) = FlipOrbitPair(x.Factors[..48], other, leg, scale, rng.Next(1, p), p);
                                int[] u = field.Images(field.Types[0], left), v = field.Images(field.Types[0], right);
                                if (!field.Valid(u) || !field.Valid(v))
                                    continue;
                                B[free[a]] = x with { Factors = u };
                                B[free[b]] = y with { Factors = v };
                                Flips++;
                                return;
                            }
                        }
                    }
            }

            // The live worker has a time budget. CPU controls pass null
            // to run the same twelve sweeps independent of machine load.
            internal void Run(long? start)
            {
                int[] slots = Enumerable.Range(0, B.Length).ToArray();
                bool Expired() => start is long t && Stopwatch.GetElapsedTime(t).TotalMilliseconds >= 43;
                for (int r = 0; r < 12 && Errors > 0 && !Expired(); r++)
                {
                    rng.Shuffle(slots);
                    foreach (int j in slots)
                    {
                        if (Expired() || Errors == 0)
                            return;
                        Move(j, -1);
                        for (int k = 0; k < 6 && Errors > 0; k++)
                            Move(j, rng.Next(48));
                    }
                    if (Errors != 0 && !Expired())
                        Solve();
                    if (Errors != 0 && !Expired() && r % 2 == 1)
                        Batch();
                    if (Errors != 0 && !Expired() && r % 3 == 2)
                        Flip();
                }
            }
        }
    }
}
