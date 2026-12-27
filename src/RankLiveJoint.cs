using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    internal sealed record JointPrepared(int[] X, int P, int[] Starts, int[] Axes, int[][]? Images,
        int[][][]? Blocks, int Cols, int Trials, uint Seed, int[] Offsets, int[] Terms, byte[] Rhs,
        Func<int[], bool>? Accept, int MaxDistinct = 24);

    internal static JointPrepared PrepareJoint(int[] x, int p, int[] starts, int[] axes, int[][]? images,
        int seed, int trials, int[][][]? blocks = null, Func<int[], bool>? accept = null, int maxDistinct = 24)
    {
        int n = 16 * starts.Length;
        int[] offsets = new int[n + 1], sum = new int[4096], touched = new int[4096];
        var nz = new List<int>();
        for (int j = 0; j < n; j++)
        {
            int start = starts[j / 16], axis = axes[j / 16], col = axis * 16 + j % 16, count = 0;
            int[]? image = (blocks?[j / 16] ?? images)?[col];
            int span = image?.Length ?? Width;
            for (int u = 0; u < span; u++)
            {
                int scale = image?[u] ?? (u == col ? 1 : 0);
                if (scale == 0) continue;
                // S3 sends this leg to a different mode in each image.
                int mode = u % Width / 16;
                int t = start + u / Width * Width;
                int b = t + 16 * ((mode + 1) % 3), c = t + 16 * ((mode + 2) % 3);
                for (int v = 0; v < 16; v++) if (x[b + v] != 0)
                    for (int w = 0; w < 16; w++) if (x[c + w] != 0)
                    {
                        int id = Index47(mode, u % 16, 16 * v + w);
                        if (sum[id] == 0) touched[count++] = id;
                        sum[id] += scale * x[b + v] * x[c + w];
                    }
            }
            Array.Sort(touched, 0, count);
            for (int h = 0; h < count; h++)
            {
                int id = touched[h], v = sum[id] % p;
                if (v != 0) nz.Add((id << 8) | (v << 4) | Reciprocal(v, p));
                sum[id] = 0;
            }
            offsets[j + 1] = nz.Count;
        }
        byte[] rhs = Array.ConvertAll(FieldResidual(x, p), v => (byte)v);
        return new(x, p, starts, axes, images, blocks, n, trials, (uint)seed, offsets, [.. nz], rhs, accept, maxDistinct);
    }

    internal static (int[] X, int Errors) ReplayJoint(JointPrepared prep, ReadOnlySpan<byte> delta, ReadOnlySpan<int> scores)
    {
        int n = prep.Cols, p = prep.P, trials = prep.Trials;
        int initErrors = prep.Rhs.Count(v => v != 0);
        int[] order = Enumerable.Range(0, trials).ToArray();
        var keys = scores[..trials].ToArray();
        Array.Sort(keys, order);
        var y = new int[prep.X.Length];
        // Deduplicate CUDA proposals before applying the structural acceptance
        // limit (default 24 distinct finalists for FullFeasible, 128..256 for cheap 4x4 rank sums).
        int maxDistinct = Math.Clamp(prep.MaxDistinct, 1, 256);
        Span<int> seenIdx = stackalloc int[maxDistinct];
        Span<int> seenScore = stackalloc int[maxDistinct];
        Span<ulong> seenHash = stackalloc ulong[maxDistinct];
        int distinctChecked = 0;
        foreach (int i in order)
        {
            int sc = scores[i];
            int baseOff = n * i;
            var slice = delta.Slice(baseOff, n);
            if (sc > 0 && prep.Accept != null)
            {
                ulong h = 14695981039346656037UL;
                var words = MemoryMarshal.Cast<byte, ulong>(slice);
                for (int w = 0; w < words.Length; w++) h = unchecked((h ^ words[w]) * 1099511628211UL);
                for (int j = words.Length * 8; j < n; j++) h = unchecked((h ^ slice[j]) * 1099511628211UL);
                bool dup = false;
                for (int s = distinctChecked - 1; s >= 0; s--)
                {
                    if (seenScore[s] != sc) continue;
                    if (seenHash[s] == h && delta.Slice(n * seenIdx[s], n).SequenceEqual(slice))
                    {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (distinctChecked >= maxDistinct) break;
                seenScore[distinctChecked] = sc;
                seenHash[distinctChecked] = h;
                seenIdx[distinctChecked] = i;
                distinctChecked++;
            }
            prep.X.CopyTo(y, 0);
            for (int j = 0; j < n; j++)
            {
                int v = slice[j];
                if (v == 0) continue;
                int start = prep.Starts[j / 16], col = prep.Axes[j / 16] * 16 + j % 16;
                int[]? image = (prep.Blocks?[j / 16] ?? prep.Images)?[col];
                if (image == null) y[start + col] = (y[start + col] + v) % p;
                else for (int u = 0; u < image.Length; u++)
                    y[start + u] = (y[start + u] + v * image[u]) % p;
            }
            if (scores[i] != 0 && (!HasProducts(y) || prep.Accept?.Invoke(y) == false)) continue;
            if (FieldResidual(y, p).Count(v => v != 0) != scores[i])
                throw new InvalidDataException("Joint field replay");
            return (y, scores[i]);
        }
        return (prep.X, initErrors);
    }

    internal static (int[] X, int Errors, float Ms)[] JointBatchStep(JointPrepared[] systems)
    {
        var results = new (int[] X, int Errors, float Ms)[systems.Length];
        var active = new List<int>(systems.Length);
        int totalOff = 0, totalTerms = 0, totalRhs = 0, totalScores = 0, totalDelta = 0;
        for (int s = 0; s < systems.Length; s++)
        {
            var sys = systems[s];
            if (sys.Terms.Length == 0)
            {
                results[s] = (sys.X, sys.Rhs.Count(v => v != 0), 0);
                continue;
            }
            active.Add(s);
            totalOff += sys.Cols + 1;
            totalTerms += sys.Terms.Length;
            totalRhs += 4096;
            totalScores += sys.Trials;
            totalDelta += sys.Cols * sys.Trials;
        }
        if (active.Count == 0) return results;

        int m = active.Count;
        int[] primes = new int[m], rows = new int[m], cols = new int[m], sides = new int[m], trials = new int[m], passes = new int[m];
        uint[] seeds = new uint[m];
        int[] allOff = new int[totalOff], allTerms = new int[totalTerms], allScores = new int[totalScores];
        byte[] allRhs = new byte[totalRhs], allDelta = new byte[totalDelta];
        int[] scoreStarts = new int[m], deltaStarts = new int[m];
        int offCur = 0, termCur = 0, rhsCur = 0, scoreCur = 0, deltaCur = 0;
        for (int k = 0; k < m; k++)
        {
            var sys = systems[active[k]];
            primes[k] = sys.P;
            rows[k] = 4096;
            cols[k] = sys.Cols;
            sides[k] = 1;
            trials[k] = sys.Trials;
            passes[k] = 2;
            seeds[k] = sys.Seed;
            sys.Offsets.CopyTo(allOff, offCur);
            sys.Terms.CopyTo(allTerms, termCur);
            sys.Rhs.CopyTo(allRhs, rhsCur);
            scoreStarts[k] = scoreCur;
            deltaStarts[k] = deltaCur;
            offCur += sys.Cols + 1;
            termCur += sys.Terms.Length;
            rhsCur += 4096;
            scoreCur += sys.Trials;
            deltaCur += sys.Cols * sys.Trials;
        }

        float batchMs;
        fixed (int* pPrimes = primes, pRows = rows, pCols = cols, pSides = sides, pTrials = trials, pPasses = passes)
        fixed (uint* pSeeds = seeds)
        fixed (int* pOff = allOff, pTerms = allTerms, pScores = allScores)
        fixed (byte* pRhs = allRhs, pDelta = allDelta)
        {
            int rc = MatrixMath.FieldKernels.FieldModesBatch(m, pPrimes, pRows, pCols, pSides, pTrials, pPasses,
                pSeeds, pOff, pTerms, pRhs, pDelta, pScores, out batchMs);
            if (rc != 0) throw new InvalidOperationException($"CUDA joint batch solve failed ({rc})");
        }
        float perMs = batchMs / m;
        if (m == 1)
        {
            int idx = active[0];
            var sys = systems[idx];
            var (y, err) = ReplayJoint(sys, allDelta.AsSpan(0, sys.Cols * sys.Trials), allScores.AsSpan(0, sys.Trials));
            results[idx] = (y, err, perMs);
        }
        else
        {
            Parallel.For(0, m, k =>
            {
                int idx = active[k];
                var sys = systems[idx];
                var (y, err) = ReplayJoint(sys,
                    allDelta.AsSpan(deltaStarts[k], sys.Cols * sys.Trials),
                    allScores.AsSpan(scoreStarts[k], sys.Trials));
                results[idx] = (y, err, perMs);
            });
        }
        return results;
    }

    // One leg per distinct product or signed orbit. Holding the other
    // two fixed makes this an exact linear system even for mixed modes.
    // Each column collects all coincident images before reducing modulo p.
    private static (int[] X, int Errors, float Ms) JointStep(int[] x, int p, int[] starts,
        int[] axes, int[][]? images, int seed, int trials, int[][][]? blocks = null, Func<int[], bool>? accept = null, int maxDistinct = 24) =>
        JointBatchStep([PrepareJoint(x, p, starts, axes, images, seed, trials, blocks, accept, maxDistinct)])[0];

    private sealed partial class LiveDefect
    {
        public long JointTried { get; set; }
        public long JointEscapes { get; set; }
        public long JointScreened { get; set; }
        public long JointSolves { get; set; }
        public long JointGains { get; set; }
        public long JointStructGains { get; set; }
        public double JointMs { get; set; }

        public sealed record PartialTarget(int Id, int P, Entry Leader, long Visits = 0, long Solves = 0);
        public PartialTarget[] Targets { get; set; } = [];
        public long Joint47 { get; set; }
        public long JointPoolTurn { get; set; }
        public long JointPrimeSelected { get; set; }
        public long JointPoolSelected { get; set; }

        internal void ImportPartial()
        {
            if (Targets.Length != 0) return;
            using var file = File.OpenRead("fixtures/partial.json");
            using var doc = JsonDocument.Parse(file);
            var targets = new List<PartialTarget>();
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                int id = row.GetProperty("index").GetInt32();
                var raw = row.GetProperty("terms").Deserialize<int[][][]>()!
                    .SelectMany(term => term.SelectMany(leg => leg)).ToArray();
                if (raw.Length != 47 * Width) throw new InvalidDataException("Partial target length");
                foreach (int p in new[] { 7, 11, 13 })
                {
                    byte[] f = Array.ConvertAll(raw, v => (byte)Mod(v, p));
                    targets.Add(new(id, p, Inspect(f, 3, [], p)));
                }
            }
            Targets = [.. targets];
        }

        internal void ReturnPartial(int index, int[] x, int errors)
        {
            var t = Targets[index];
            if (errors < t.Leader.Errors)
                Targets[index] = t with { Leader = Inspect(Pack(x), errors, [], t.P) };
        }

        internal (int[]? Hit, double Ms, int P) JointRepair(int rank, int seed, int trials = 2048,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null) =>
            JointRepairBatch(rank, seed, 1, trials, feasibleLanes);

        internal (int[]? Hit, double Ms, int P) JointRepairBatch(int rank, int seed, int batchSize = 4, int trials = 2048,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null)
        {
            int count = Math.Clamp(batchSize, 1, 8);
            var pickedLanes = count > 1 && feasibleLanes != null ? new HashSet<LiveState.PrimeLane>(count) : null;
            var pickedTargets = count > 1 ? new HashSet<int>(count) : null;
            var jobs = new List<(int Target, int P, int ParentRank, int WidthIdx, bool Perturb, bool UseQuotient, long CutTurn,
                Entry Parent, LiveState.PrimeLane? PrimeLane, int Seed)>(count);

            for (int s = 0; s < count; s++)
            {
                int itemSeed = s == 0 ? seed : unchecked(seed + s * 1000000007) & int.MaxValue;
                var rng = new Random(itemSeed);
                int target = -1, p = 7, parentRank = rank, widthIdx;
                bool perturb, useQuotient;
                long slotTurn = JointTried++, cutTurn;
                long srcMod = slotTurn & 3;
                Entry parent;
                LiveState.PrimeLane? primeLane = null;
                // Decouple source selection (Targets 50%, PrimeLanes 25%, Pool 25% at R47;
                // PrimeLanes 75%, Pool 25% below R47) from window-width and perturbation counters.
                if (rank == 47 && Targets.Length > 0 && (srcMod & 1) == 0)
                {
                    long visit = Joint47++;
                    target = (int)(visit % Targets.Length);
                    if (pickedTargets != null && !pickedTargets.Add(target))
                        target = Enumerable.Range(0, Targets.Length).FirstOrDefault(t => pickedTargets.Add(t), target);
                    var lane = Targets[target];
                    parent = lane.Leader;
                    p = lane.P;
                    long lv = lane.Visits;
                    widthIdx = (int)(lv & 3);
                    perturb = ((lv >> 2) & 1) == 1;
                    useQuotient = ((lv + target) & 1) == 0;
                    cutTurn = lv + target;
                    Targets[target] = lane with { Visits = lv + 1 };
                }
                else if (feasibleLanes != null && (rank == 47 ? srcMod == 1 : srcMod != 3))
                {
                    primeLane = feasibleLanes
                        .Where(l => (pickedLanes == null || !pickedLanes.Contains(l)) &&
                            l.Rank <= rank && (rank - l.Rank) % 2 == 0 &&
                            l.FeasibleBest.Length == l.Rank * Width && l.FeasibleErrors is > 0 and <= 36)
                        .MinBy(l => (l.JointVisits / l.FrontierWeight, l.IsPriorityFrontier ? 0 : 1, l.P == 13 ? 1 : 0, l.FeasibleErrors + l.FeasibleCrossFloor));
                    if (primeLane != null)
                    {
                        pickedLanes?.Add(primeLane);
                        JointPrimeSelected++;
                        long jv = primeLane.JointVisits++;
                        parentRank = primeLane.Rank;
                        p = primeLane.P;
                        var (parentFactors, parentErrors) = primeLane.SelectFeasibleParent(jv);
                        parent = Inspect(Pack(parentFactors), parentErrors, [], p);
                        // Latin-square schedule so every (champion, width) in 4x4 occurs once per 16 visits.
                        widthIdx = (int)(((jv >> 2) + jv) & 3);
                        perturb = (((jv >> 4) + jv) & 1) == 1;
                        useQuotient = true;
                        cutTurn = jv;
                    }
                    else
                    {
                        var pool = Pool(7, rank);
                        var all = pool.Archive.Concat(pool.Starts).Where(e => e.Errors > 0).ToArray();
                        var parents = all.Where(e => e.Errors <= 64).ToArray();
                        if (parents.Length == 0) parents = all.OrderBy(e => e.Errors).Take(4).ToArray();
                        if (parents.Length == 0) continue;
                        JointPoolSelected++;
                        long pt = JointPoolTurn++;
                        parent = parents[rng.Next(parents.Length)];
                        widthIdx = (int)(pt & 3);
                        perturb = ((pt >> 2) & 1) == 1;
                        useQuotient = ((pt >> 3) & 1) == 0;
                        cutTurn = pt;
                    }
                }
                else
                {
                    var pool = Pool(7, rank);
                    var all = pool.Archive.Concat(pool.Starts).Where(e => e.Errors > 0).ToArray();
                    var parents = all.Where(e => e.Errors <= 64).ToArray();
                    if (parents.Length == 0) parents = all.OrderBy(e => e.Errors).Take(4).ToArray();
                    if (parents.Length == 0) continue;
                    JointPoolSelected++;
                    long pt = JointPoolTurn++;
                    parent = parents[rng.Next(parents.Length)];
                    widthIdx = (int)(pt & 3);
                    perturb = ((pt >> 2) & 1) == 1;
                    useQuotient = ((pt >> 3) & 1) == 0;
                    cutTurn = pt;
                }
                jobs.Add((target, p, parentRank, widthIdx, perturb, useQuotient, cutTurn, parent, primeLane, itemSeed));
            }
            if (jobs.Count == 0) return (null, 0, 7);

            int m = jobs.Count;
            var activeStates = new (int JobIdx, int P, int ParentRank, Entry Parent, LiveState.PrimeLane? PrimeLane,
                int[] X, int[] Starts, int[] Axes, Func<int[], bool>? Accept, Random Rng, int Best, int[]? Winner,
                int[]? StructWinner, int StructErrors)[m];
            bool[] alive = new bool[m];
            bool[] escaped = new bool[m];
            bool[] screened = new bool[m];

            void PrepareJob(int k)
            {
                var job = jobs[k];
                var rng = new Random(job.Seed ^ 0x5bd1e995);
                int p = job.P, parentRank = job.ParentRank;
                var parent = job.Parent;
                var primeLane = job.PrimeLane;
                int desiredWidth = 12 + 4 * job.WidthIdx;
                int[] x = Array.ConvertAll(parent.Factors, v => (int)v);
                int cell = parent.Support[rng.Next(parent.Errors)] >> 8;
                int[] ids;
                if (primeLane != null || job.UseQuotient)
                {
                    int[] res = FieldResidual(x, p);
                    ids = LiveState.SelectQuotientWindow(x, res, p, desiredWidth, rng, out int coverBound);
                    if (primeLane != null && coverBound > ids.Length && coverBound <= Math.Min(24, parentRank))
                        ids = LiveState.SelectQuotientWindow(x, res, p, Math.Min(24, coverBound), rng, out _);
                }
                else
                {
                    int width = Math.Min(desiredWidth, parentRank);
                    int[] order = Enumerable.Range(0, parentRank).ToArray();
                    rng.Shuffle(order);
                    int Touch(int t) => Enumerable.Range(0, 3).Count(a =>
                        parent.Factors[Width * t + 16 * a + ((cell >> (8 - 4 * a)) & 15)] != 0);
                    ids = order.OrderByDescending(Touch).Take(width / 2).Concat(order).Distinct().Take(width).ToArray();
                }
                ulong mask = ids.Aggregate(0UL, ( bits, t) => bits | (1UL << t));
                if (primeLane == null)
                {
                    if ((job.CutTurn / 4 + job.CutTurn % 4) % 4 == 0) escaped[k] = true;
                    else if (Screen(parent, p, mask, out _)) { screened[k] = true; return; }
                }
                int[] starts = ids.Select(t => t * Width).ToArray();
                var axes = ids.Select(_ => rng.Next(3)).ToArray();
                if (job.Perturb)
                    for (int i = 0; i < Math.Min(2, starts.Length); i++)
                        for (int a = 0; a < 3; a++) if (a != axes[i])
                        {
                            int pos = starts[i] + 16 * a + ((cell >> (8 - 4 * a)) & 15);
                            if (x[pos] == 0) x[pos] = rng.Next(1, p);
                        }
                Func<int[], bool>? accept = primeLane != null ? y => LiveState.FullFeasible(y, p) : null;
                activeStates[k] = (k, p, parentRank, parent, primeLane, x, starts, axes, accept, rng, parent.Errors, null, null, 4097);
                alive[k] = true;
            }

            if (m == 1) PrepareJob(0);
            else Parallel.For(0, m, PrepareJob);

            int liveCount = 0;
            for (int k = 0; k < m; k++)
            {
                if (escaped[k]) JointEscapes++;
                if (screened[k]) JointScreened++;
                if (alive[k]) liveCount++;
            }
            if (liveCount == 0) return (null, 0, jobs[0].P);

            int[] liveMap = Enumerable.Range(0, m).Where(k => alive[k]).ToArray();
            double totalMs = 0;
            for (int pass = 0; pass < 3; pass++)
            {
                var preps = new JointPrepared[liveCount];
                int[] passSeeds = new int[liveCount];
                for (int idx = 0; idx < liveCount; idx++)
                    passSeeds[idx] = activeStates[liveMap[idx]].Rng.Next();

                if (liveCount == 1)
                {
                    var st = activeStates[liveMap[0]];
                    preps[0] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, passSeeds[0], trials, accept: st.Accept);
                }
                else
                {
                    Parallel.For(0, liveCount, idx =>
                    {
                        var st = activeStates[liveMap[idx]];
                        preps[idx] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, passSeeds[idx], trials, accept: st.Accept);
                    });
                }

                var solved = JointBatchStep(preps);
                JointSolves += liveCount;
                for (int idx = 0; idx < liveCount; idx++)
                {
                    int k = liveMap[idx];
                    var st = activeStates[k];
                    var res = solved[idx];
                    JointMs += res.Ms;
                    totalMs += res.Ms;
                    bool acceptedProposal = !res.X.AsSpan().SequenceEqual(st.X);
                    st.X = res.X;
                    if (res.Errors == 0)
                    {
                        int[] hit = st.X.Chunk(Width).Where(t => HasProducts(t)).SelectMany(t => t).ToArray();
                        return (hit, totalMs, st.P);
                    }
                    if (res.Errors < st.Best) { st.Best = res.Errors; st.Winner = st.X; }
                    if (st.PrimeLane != null && acceptedProposal &&
                        (st.PrimeLane.FeasibleBest.Length == 0 || res.Errors <= st.PrimeLane.FeasibleErrors || res.Errors <= 40))
                    {
                        LiveState.AcceptJointFeasible(st.PrimeLane, res.X, res.Errors, out bool anyRecord, precheckedFeasible: true);
                        if (anyRecord)
                        {
                            st.StructWinner = res.X;
                            st.StructErrors = res.Errors;
                        }
                    }
                    for (int i = 0; i < st.Axes.Length; i++) st.Axes[i] = (st.Axes[i] + 1) % 3;
                    activeStates[k] = st;
                }
            }

            foreach (int k in liveMap)
            {
                var st = activeStates[k];
                int target = jobs[k].Target;
                if (target >= 0)
                {
                    var lane = Targets[target];
                    Targets[target] = lane with
                    {
                        Solves = lane.Solves + 3,
                        Leader = st.Winner == null ? st.Parent : Inspect(Pack(st.Winner), st.Best, [], st.P)
                    };
                }
                if (st.Winner != null)
                {
                    JointGains++;
                    if (st.P == 7 && st.ParentRank >= 46)
                    {
                        int island = Array.IndexOf(Pool(st.P, st.ParentRank).Starts, st.Parent);
                        if (island >= 0) ReturnStart(island, st.Winner, st.Best);
                        Seed(st.Winner, st.P);
                    }
                }
                else if (st.StructWinner != null)
                {
                    JointGains++;
                    JointStructGains++;
                    if (st.P == 7 && st.ParentRank >= 46 && st.StructErrors <= 36)
                        Seed(st.StructWinner, st.P);
                }
            }
            return (null, totalMs, jobs[liveMap[0]].P);
        }
    }
}
