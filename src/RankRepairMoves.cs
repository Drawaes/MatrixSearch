using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    [LibraryImport("matrix_rank", EntryPoint = "rank_repair")]
    private static unsafe partial int ScoreRepairs(int* factors, int rank, int* residual, int* moves, int count, long* costs, float* ms);

    private const int MoveSize = 2 + 2 * Width, MoveCapacity = 2048;
    private sealed class RepairMoves(int[] f, int d, int[] residual)
    {
        private readonly int[] moves = new int[MoveSize * MoveCapacity];
        private readonly long[] costs = new long[3 * MoveCapacity];
        // Compare entire replacements, since distinct pivots can propose the same edit.
        private sealed class ProposalComparer(int[] buffer) : IEqualityComparer<int>
        {
            public bool Equals(int x, int y)
            {
                int length = buffer[x] == buffer[x + 1] ? Width + 2 : MoveSize;
                return buffer.AsSpan(x, length).SequenceEqual(buffer.AsSpan(y, length));
            }
            public int GetHashCode(int p)
            {
                uint hash = 2166136261;
                int length = buffer[p] == buffer[p + 1] ? Width + 2 : MoveSize;
                for (int j = 0; j < length; j++)
                    hash = unchecked((hash ^ (uint)buffer[p + j]) * 16777619);
                return (int)hash;
            }
        }
        public int Count { get; private set; }
        public int Paired { get; private set; }
        public int TwoLeg { get; private set; }
        public int ThreeLeg { get; private set; }
        public int Coordinated { get; private set; }

        public unsafe double Evaluate()
        {
            float ms;
            fixed (int* x = f, r = residual, m = moves)
            fixed (long* c = costs)
            {
                int error = ScoreRepairs(x, f.Length / Width, r, m, Count, c, &ms);
                if (error != 0)
                    throw new InvalidOperationException($"CUDA repair failed ({error})");
            }
            return ms;
        }

        public GridCost Cost(int i) => new((int)costs[i * 3], (int)costs[i * 3 + 1], costs[i * 3 + 2]);

        public int[] Apply(int i)
        {
            int[] result = (int[])f.Clone();
            int p = i * MoveSize;
            Array.Copy(moves, p + 2, result, moves[p] * Width, Width);
            if (moves[p] != moves[p + 1])
                Array.Copy(moves, p + 2 + Width, result, moves[p + 1] * Width, Width);
            return result;
        }

        // Solve a missed equation for the last leg after changing zero, one
        // or two of the other coordinates. A second term can cancel spillover.
        public void Generate(Random random, bool coordinate = true)
        {
            HashSet<int> seen = new(new ProposalComparer(moves));
            void Commit(int p, int changed)
            {
                if (changed == 0 || !seen.Add(p))
                    return;
                if (changed == 2)
                    TwoLeg++;
                if (changed == 3)
                    ThreeLeg++;
                if (moves[p] != moves[p + 1])
                    Paired++;
                Count++;
            }
            List<int> targets = [], extras = [];
            for (int n = 0; n < residual.Length; n++)
                if (residual[n] != 0)
                    (RequiredCells[n] == 1 ? targets : extras).Add(n);
            random.Shuffle(CollectionsMarshal.AsSpan(targets));
            random.Shuffle(CollectionsMarshal.AsSpan(extras));
            int rank = f.Length / Width;
            int[] sizes = new int[rank * 3];
            for (int i = 0; i < f.Length; i++)
                if (f[i] != 0)
                    sizes[i / 16]++;
            if (coordinate && targets.Count + extras.Count >= 2)
            {
                GeneratePairs(random, targets, extras, sizes, seen);
                Coordinated = Count;
            }
            int[] coord = new int[3], v = new int[3], old = new int[3];
            for (int pass = 0; pass < 20 && Count < MoveCapacity; pass++)
            {
                var cells = (pass % 2 == 0 && targets.Count > 0 || extras.Count == 0) ? targets : extras;
                if (cells.Count == 0)
                    break;
                int n = cells[random.Next(cells.Count)];
                if (pass / 2 < cells.Count)
                    n = cells[pass / 2];
                coord[0] = n >> 8;
                coord[1] = 16 + (n >> 4 & 15);
                coord[2] = 32 + (n & 15);
                int Reach(int t)
                {
                    int matches = 0, footprint = 1;
                    for (int l = 0; l < 3; l++)
                    {
                        if (f[t * Width + coord[l]] != 0)
                            matches++;
                        footprint *= sizes[t * 3 + l];
                    }
                    return 4096 * matches - footprint + random.Next(32);
                }
                int[] ranked = Enumerable.Range(0, rank).Select(t => (t, score: Reach(t)))
                    .OrderByDescending(x => x.score).Select(x => x.t).ToArray();
                foreach (int t in ranked.Take(10).Append(random.Next(rank)))
                {
                    int start = t * Width;
                    for (int l = 0; l < 3; l++)
                        old[l] = f[start + coord[l]];
                    int wanted = old[0] * old[1] * old[2] + residual[n];
                    void Submit(int partner = -1, int site = -1, int value = 0)
                    {
                        if (Count == MoveCapacity)
                            return;
                        int changed = 0;
                        for (int l = 0; l < 3; l++)
                        {
                            if (old[l] == v[l])
                                continue;
                            if (Math.Abs(v[l]) > GridLimit(coord[l], d) || v[l] == 0 && sizes[t * 3 + l] == 1)
                                return;
                            changed++;
                        }
                        if (changed == 0)
                            return;
                        int p = Count * MoveSize;
                        moves[p] = t;
                        moves[p + 1] = partner < 0 ? t : partner;
                        Array.Copy(f, start, moves, p + 2, Width);
                        for (int l = 0; l < 3; l++)
                            moves[p + 2 + coord[l]] = v[l];
                        if (partner >= 0)
                        {
                            Array.Copy(f, partner * Width, moves, p + 2 + Width, Width);
                            moves[p + 2 + Width + site % Width] = value;
                        }
                        Commit(p, changed);
                    }
                    // Fit all 48 entries from the three fibers through this pivot.
                    // Add the old term back before taking the rank-one ratios.
                    void FitFibers()
                    {
                        if (Count == MoveCapacity || wanted == 0)
                            return;
                        int p = Count * MoveSize, changed = 0;
                        moves[p] = moves[p + 1] = t;
                        for (int l = 0; l < 3; l++)
                        {
                            int a = (l + 1) % 3, b = (l + 2) % 3;
                            int ab = v[a] * v[b], limit = GridLimit(16 * l, d);
                            if (ab == 0)
                                return;
                            bool different = false;
                            for (int k = 0; k < 16; k++)
                            {
                                int index = 16 * l + k, original = f[start + index];
                                int m = SliceIndex(l, k, coord[a] % 16, coord[b] % 16);
                                int x = (int)Math.Round((residual[m] + original * old[a] * old[b]) / (double)ab);
                                if (Math.Abs(x) > limit)
                                    return;
                                moves[p + 2 + index] = x;
                                different |= x != original;
                            }
                            if (different)
                                changed++;
                        }
                        Commit(p, changed);
                    }
                    for (int l = 0; l < 3; l++)
                    {
                        int a = (l + 1) % 3, b = (l + 2) % 3;
                        for (int trial = 0; trial < 9 && Count < MoveCapacity; trial++)
                        {
                            int unit = trial >= 7 ? 1 : d;
                            v[a] = trial == 0 ? old[a] : trial % 2 == 1 ? unit : -unit;
                            v[b] = trial < 3 ? old[b] : trial % 4 < 2 ? unit : -unit;
                            int ab = v[a] * v[b];
                            if (ab == 0)
                                continue;
                            v[l] = (int)Math.Round((double)wanted / ab);
                            if (Math.Abs(v[l]) > GridLimit(coord[l], d))
                                continue;
                            int before = Count;
                            Submit();
                            if (wanted == ab * v[l] && (trial == 0 || trial == 3))
                                FitFibers();
                            if (Count == before)
                                continue;
                            // Find a formerly correct slice entry disturbed by this edit.
                            for (int off = 0; off < 16; off++)
                            {
                                int k = (off + pass) % 16;
                                int m = SliceIndex(l, k, coord[a] % 16, coord[b] % 16);
                                int delta = f[start + 16 * l + k] * (old[a] * old[b] - ab);
                                if (delta == 0 || residual[m] != 0)
                                    continue;
                                foreach (int u in ranked)
                                {
                                    if (u == t)
                                        continue;
                                    int w = f[u * Width + coord[a]] * f[u * Width + coord[b]];
                                    if (w == 0 || delta % w != 0)
                                        continue;
                                    int site = u * Width + 16 * l + k, value = f[site] + delta / w;
                                    if (Math.Abs(value) > GridLimit(site, d) || value == 0 && sizes[u * 3 + l] == 1)
                                        continue;
                                    Submit(u, site, value);
                                    break;
                                }
                                break;
                            }
                        }
                    }
                    if (Count == MoveCapacity)
                        break;
                }
            }
        }

        // Two different products make the chosen coordinates jointly linear.
        // Solve both faulty equations exactly, including cross-effects. CUDA
        // then charges for all spillover in the remaining 4,094 equations.
        private void GeneratePairs(Random random, List<int> targets, List<int> extras, int[] sizes, HashSet<int> seen)
        {
            int[] cells = [.. targets.Take(12), .. extras.Take(12)];
            static int Coord(int n, int l) => (n >> (8 - 4 * l)) & 15;
            int Weight(int site, int cell)
            {
                int t = site / Width * Width, leg = site % Width / 16;
                if (site % 16 != Coord(cell, leg))
                    return 0;
                int a = (leg + 1) % 3, b = (leg + 2) % 3;
                return f[t + 16 * a + Coord(cell, a)] * f[t + 16 * b + Coord(cell, b)];
            }
            bool Allowed(int site, long value) => Math.Abs(value) <= GridLimit(site, d) &&
                (value != 0 || sizes[site / 16] > 1);
            int[][] sites = new int[cells.Length][];
            for (int j = 0; j < cells.Length; j++)
            {
                int n = cells[j];
                sites[j] = Enumerable.Range(0, f.Length / 16)
                    .Select(i => 16 * i + Coord(n, i % 3)).Where(i => Weight(i, n) != 0).ToArray();
                random.Shuffle(sites[j]);
            }
            for (int visit = 0; visit < Math.Min(24, cells.Length * (cells.Length - 1)) && Count < 384; visit++)
            {
                int a = visit % cells.Length, b = (a + 1 + visit / cells.Length) % cells.Length;
                int m = cells[a], n = cells[b], limit = Math.Min(384, Count + 48);
                foreach (int i in sites[a].Take(16))
                {
                    long x = Weight(i, m), y = Weight(i, n);
                    foreach (int j in sites[b].Take(16))
                    {
                        if (Count >= limit)
                            break;
                        if (i / Width == j / Width)
                            continue;
                        long u = Weight(j, m), v = Weight(j, n), det = x * v - y * u;
                        if (det == 0)
                            continue;
                        long di = residual[m] * v - residual[n] * u, dj = residual[n] * x - residual[m] * y;
                        if (di == 0 || dj == 0 || di % det != 0 || dj % det != 0)
                            continue;
                        long left = f[i] + di / det, right = f[j] + dj / det;
                        if (!Allowed(i, left) || !Allowed(j, right))
                            continue;
                        int p = Count * MoveSize;
                        moves[p] = Math.Min(i, j) / Width;
                        moves[p + 1] = Math.Max(i, j) / Width;
                        Array.Copy(f, moves[p] * Width, moves, p + 2, Width);
                        Array.Copy(f, moves[p + 1] * Width, moves, p + 2 + Width, Width);
                        moves[p + 2 + (i < j ? 0 : Width) + i % Width] = (int)left;
                        moves[p + 2 + (i < j ? Width : 0) + j % Width] = (int)right;
                        if (seen.Add(p))
                        {
                            Paired++;
                            Count++;
                        }
                    }
                }
            }
        }
    }
}
