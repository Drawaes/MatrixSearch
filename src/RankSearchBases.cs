internal static partial class RankGpu
{
    // Exact modular ranks are unchanged by invertible transformations over the
    // field. The three contracted matrices transform by left/right basis changes.
    private static int FieldMatrixRank(int[] a, int rows, int cols)
    {
        int rank = 0;
        for (int i = 0; i < rows; i++)
        {
            int p = i * cols, c = 0;
            while (c < cols && a[p + c] % Prime == 0)
                c++;
            if (c == cols)
                continue;
            rank++;
            for (int j = i + 1; j < rows; j++)
            {
                int q = j * cols;
                long u = a[p + c], v = a[q + c];
                if (v == 0)
                    continue;
                for (int n = 0; n < cols; n++)
                    a[q + n] = (int)((u * a[q + n] - v * a[p + n]) % Prime);
            }
        }
        return rank;
    }

    private static int InvariantScore(int[] residual)
    {
        int score = 0;
        int[] unfold = new int[4096], contract = new int[256];
        for (int l = 0; l < 3; l++)
        {
            Array.Clear(contract);
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                    {
                        int v = residual[SliceIndex(l, i, j, k)] % Prime;
                        unfold[i * 256 + j * 16 + k] = v;
                        if (i % 4 == j / 4)
                            contract[(i / 4 * 4 + j % 4) * 16 + k] += v;
                    }
            score += 64 * FieldMatrixRank(unfold, 16, 256) + FieldMatrixRank(contract, 16, 16);
        }
        return score;
    }

    internal sealed record SearchBase(RepairPoint Point, ulong Key, int Score);
    internal sealed partial class Progress
    {
        public SearchBase[] Bases { get; set; } = [];
        public long InvariantWins { get; set; }
        public long BaseChanges { get; set; }
        public long GuidedGroups { get; set; }
        public long GuidedVisits { get; set; }
        public long AlternateVisits { get; set; }
        public long AuditedSkips { get; set; }
    }

    private static void ValidateBases(Progress h, int rank)
    {
        if (h.Routes.Length != 4 || h.Routes.Any(r => r.Visits < 0 || r.Fits < 0 || r.Gains < 0 || r.Ms < 0 || !double.IsFinite(r.Ms)) || h.AuditedSkips < 0 || h.Bases.Length > 6 || h.Bases.DistinctBy(b => b.Key).Count() != h.Bases.Length ||
            h.InvariantWins < 0 || h.BaseChanges < 0 || h.GuidedGroups < 0 || h.GuidedVisits < 0 || h.AlternateVisits < 0)
            throw new InvalidDataException("Invalid structural bases");
        if (h.Bases.Length == 0)
            foreach (var p in h.RepairPool)
                OfferBase(h, p, GridResidual(p.Values, p.D));
        foreach (var b in h.Bases.Concat(h.Coordinates))
        {
            RepairPoint p = b.Point;
            if (p.Values.Length != rank * Width || !Grids.Contains(p.D) || !HasProducts(p.Values) ||
                p.Values.Where((v, i) => Math.Abs((long)v) > GridLimit(i, p.D)).Any())
                throw new InvalidDataException("Invalid search base");
            var r = GridResidual(p.Values, p.D);
            if (p.Cost != SplitCost(r) || p.Pattern != ResidualPattern(r) || b.Score != InvariantScore(r) ||
               b.Key != StructureKey(p.Values, p.D, []))
                throw new InvalidDataException("Invalid base score");
        }
    }

    private static bool OfferBase(Progress h, RepairPoint p, int[] r, bool archive = false)
    {
        int score = InvariantScore(r);
        if (!archive && h.Bases.Length == 6 && score > h.Bases[^1].Score)
            return false;
        ulong key = StructureKey(p.Values, p.D, []);
        var entry = new SearchBase(p, key, score);
        var old = h.Bases.FirstOrDefault(b => b.Key == key);
        if (archive || old != null && score == old.Score && p.Energy <= old.Point.Energy)
            CoordinateArchive(h, entry);
        if (old != null)
        {
            if (OrderBases([old, entry]).First() == old)
                return false;
            if (old.Score == score)
                h.TieUpgrades++;
        }
        bool win = h.Bases.Length > 0 && score < h.Bases[0].Score;
        if (win)
        {
            h.InvariantWins++;
            h.StructuralCredit = Math.Min(1, h.StructuralCredit + .5);
        }
        h.Bases = OrderBases(h.Bases.Where(b => b.Key != key).Append(entry)).Take(6).ToArray();
        return win;
    }

    // Find short exact dependencies modulo Prime among the chosen leg
    // vectors. A residual fiber is the first row, so the preferred circuit
    // explains a component of the missing tensor. These are proposals only.
    private static int[] Circuit(int[] f, int[] residual, int axis, Random rng, bool requireFiber = false)
    {
        int rank = f.Length / Width;
        int[] order = Enumerable.Range(0, rank).ToArray();
        rng.Shuffle(order);
        int[] cells = Enumerable.Range(0, 4096).Where(n => residual[n] != 0).ToArray();
        if (cells.Length == 0)
            return [];
        int n = cells[rng.Next(cells.Length)];
        int[] coord = [n >> 8, (n >> 4) & 15, n & 15];
        int stride = 17 + rank;
        int[] basis = new int[16 * stride], row = new int[stride];
        int[]? best = null;
        for (int j = -1; j < rank; j++)
        {
            Array.Clear(row);
            for (int i = 0; i < 16; i++)
                row[i] = j < 0 ? residual[SliceIndex(axis, i, coord[(axis + 1) % 3], coord[(axis + 2) % 3])] % Prime :
                    f[order[j] * Width + axis * 16 + i];
            row[j < 0 ? 16 : 17 + order[j]] = 1;
            bool independent = false;
            for (int col = 0; col < 16; col++)
            {
                if (row[col] == 0)
                    continue;
                int p = col * stride;
                if (basis[p + col] == 0)
                {
                    long inv = Inverse(row[col]);
                    for (int i = col; i < stride; i++)
                        basis[p + i] = (int)(inv * row[i] % Prime);
                    independent = true;
                    break;
                }
                long v = row[col];
                for (int i = col; i < stride; i++)
                    row[i] = (int)((row[i] - v * basis[p + i]) % Prime);
            }
            if (independent || j < 0)
                continue;
            int[] terms = order.Where(t => row[17 + t] != 0).ToArray();
            if (row[16] != 0 && terms.Length > 0)
                return terms;
            if (terms.Length > 0 && (best == null || terms.Length < best.Length))
                best = terms;
        }
        return requireFiber ? [] : best ?? [];
    }

    private static int[] GuidedRange(int[] f, int[] residual, int k, int count, Random rng)
    {
        int rank = f.Length / Width;
        int[] order = Enumerable.Range(0, rank).ToArray(), groups = new int[count * k];
        HashSet<ulong> distinct = [];
        int written = 0;
        int[][] circuits = Enumerable.Range(0, 12).Select(i => Circuit(f, residual, i % 3, rng)).ToArray();
        for (int i = 0; i < count; i++)
        {
            int pos = written * k;
            ulong mask = 0;
            void Include(int t)
            {
                if (pos >= (written + 1) * k || (mask & (1UL << t)) != 0)
                    return;
                mask |= 1UL << t;
                groups[pos++] = t;
            }
            int first = rng.Next(circuits.Length);
            for (int j = 0; j < 2; j++)
            {
                var c = circuits[(first + j) % circuits.Length];
                rng.Shuffle(c);
                int take = Math.Min(c.Length, k - 2);
                for (int s = 0; s < take && pos < (written + 1) * k - 2; s++)
                    Include(c[s]);
                if (i % 3 == 0)
                    break;
            }
            for (int j = 0; pos < (written + 1) * k; j++)
            {
                int swap = rng.Next(j, rank);
                (order[j], order[swap]) = (order[swap], order[j]);
                Include(order[j]);
            }
            if (!distinct.Add(mask))
                continue;
            Array.Sort(groups, written * k, k);
            written++;
        }
        return written == count ? groups : groups[..(written * k)];
    }
}
