using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    [ThreadStatic]
    private static int[]? tlsJointSum;
    [ThreadStatic]
    private static int[]? tlsJointTouched;

    private sealed class JointHostBuffers
    {
        public int[] Primes = new int[16];
        public int[] Rows = new int[16];
        public int[] Cols = new int[16];
        public int[] Sides = new int[16];
        public int[] Trials = new int[16];
        public int[] Passes = new int[16];
        public int[] Keep = new int[16];
        public uint[] Seeds = new uint[16];
        public int[] ScoreStarts = new int[16];
        public int[] DeltaStarts = new int[16];
        public int[] AllOff = new int[8192];
        public int[] AllTerms = new int[131072];
        public byte[] AllRhs = new byte[16 * 4096];
        public int[] TopCounts = new int[16];
        public int[] TopScores = new int[16 * 256];
        public byte[] TopDelta = new byte[16 * 256 * 384];

        public static void Ensure<T>(ref T[] array, int needed)
        {
            if (array.Length >= needed) return;
            int next = Math.Max(needed, array.Length + (array.Length >> 1));
            array = new T[next];
        }
    }

    [ThreadStatic]
    private static JointHostBuffers? tlsJointBuffers;

    internal sealed record JointPrepared(int[] X, int P, int[] Starts, int[] Axes, int[][]? Images,
        int[]?[][]? Blocks, int Cols, int Trials, uint Seed, int[] Offsets, int[] Terms, byte[] Rhs,
        Func<int[], bool>? Accept, int MaxDistinct = 24, int ScoreCeiling = int.MaxValue);

    internal static JointPrepared PrepareJoint(int[] x, int p, int[] starts, int[] axes, int[][]? images,
        int seed, int trials, int[]?[][]? blocks = null, Func<int[], bool>? accept = null, int maxDistinct = 24,
        int[]? knownSparseSupport = null, int scoreCeiling = int.MaxValue)
    {
        int n = 16 * starts.Length;
        int[] offsets = new int[n + 1];
        byte[] rhs;
        if (knownSparseSupport != null)
        {
            rhs = new byte[4096];
            foreach (int h in knownSparseSupport) rhs[h >> 8] = (byte)(h & 255);
        }
        else
        {
            rhs = Array.ConvertAll(FieldResidual(x, p), v => (byte)v);
        }
        if (images == null && blocks == null)
        {
            Span<int> invTable = stackalloc int[Math.Max(16, p)];
            for (int v = 1; v < p; v++) invTable[v] = Reciprocal(v, p);
            int m = starts.Length;
            Span<int> pairCounts = stackalloc int[m];
            int totalPairs = 0;
            for (int k = 0; k < m; k++)
            {
                int start = starts[k], mode = axes[k];
                int b = start + 16 * ((mode + 1) % 3), c = start + 16 * ((mode + 2) % 3);
                int nzB = 0, nzC = 0;
                for (int u = 0; u < 16; u++)
                {
                    if (Mod(x[b + u], p) != 0) nzB++;
                    if (Mod(x[c + u], p) != 0) nzC++;
                }
                pairCounts[k] = nzB * nzC;
                totalPairs += nzB * nzC;
            }
            int[] terms = new int[totalPairs * 16];
            Span<int> pairH = stackalloc int[256];
            Span<int> pairVal = stackalloc int[256];
            int cur = 0;
            for (int k = 0; k < m; k++)
            {
                int start = starts[k], mode = axes[k];
                int b = start + 16 * ((mode + 1) % 3), c = start + 16 * ((mode + 2) % 3);
                int pc = 0;
                if (mode == 1)
                {
                    // For mode 1, Index47(1, i, 16*v + w) = (w << 8) | (i << 4) | v is strictly increasing in (w, v).
                    for (int w = 0; w < 16; w++)
                    {
                        int cw = Mod(x[c + w], p);
                        if (cw == 0) continue;
                        for (int v = 0; v < 16; v++)
                        {
                            int bv = Mod(x[b + v], p);
                            if (bv == 0) continue;
                            int prod = bv * cw % p;
                            pairH[pc] = (w << 8) | v;
                            pairVal[pc] = (prod << 4) | invTable[prod];
                            pc++;
                        }
                    }
                    for (int i = 0; i < 16; i++)
                    {
                        int iMid = i << 4;
                        for (int q = 0; q < pc; q++)
                            terms[cur++] = ((pairH[q] | iMid) << 8) | pairVal[q];
                        offsets[16 * k + i + 1] = cur;
                    }
                }
                else
                {
                    // For modes 0 and 2, Index47(mode, i, h) is strictly increasing in h = 16*v + w.
                    for (int v = 0; v < 16; v++)
                    {
                        int bv = Mod(x[b + v], p);
                        if (bv == 0) continue;
                        for (int w = 0; w < 16; w++)
                        {
                            int cw = Mod(x[c + w], p);
                            if (cw == 0) continue;
                            int prod = bv * cw % p;
                            pairH[pc] = (v << 4) | w;
                            pairVal[pc] = (prod << 4) | invTable[prod];
                            pc++;
                        }
                    }
                    for (int i = 0; i < 16; i++)
                    {
                        if (mode == 0)
                        {
                            int iHigh = i << 8;
                            for (int q = 0; q < pc; q++)
                                terms[cur++] = ((iHigh | pairH[q]) << 8) | pairVal[q];
                        }
                        else
                        {
                            for (int q = 0; q < pc; q++)
                                terms[cur++] = (((pairH[q] << 4) | i) << 8) | pairVal[q];
                        }
                        offsets[16 * k + i + 1] = cur;
                    }
                }
            }
            return new(x, p, starts, axes, null, null, n, trials, (uint)seed, offsets, terms, rhs, accept, maxDistinct, scoreCeiling);
        }

        int[] sum = tlsJointSum ??= new int[4096];
        int[] touched = tlsJointTouched ??= new int[4096];
        Span<int> invLookup = stackalloc int[Math.Max(16, p)];
        for (int v = 1; v < p; v++) invLookup[v] = Reciprocal(v, p);
        var nz = new List<int>(n * 16);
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
                if (v != 0) nz.Add((id << 8) | (v << 4) | invLookup[v]);
                sum[id] = 0;
            }
            offsets[j + 1] = nz.Count;
        }
        return new(x, p, starts, axes, images, blocks, n, trials, (uint)seed, offsets, [.. nz], rhs, accept, maxDistinct, scoreCeiling);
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
            if (sc > prep.ScoreCeiling) break;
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

    internal static (int[] X, int Errors) ReplayJointTop(JointPrepared prep, ReadOnlySpan<byte> topDelta, ReadOnlySpan<int> topScores, int kept)
    {
        int n = prep.Cols, p = prep.P;
        int initErrors = prep.Rhs.Count(v => v != 0);
        var y = new int[prep.X.Length];
        int maxDistinct = Math.Clamp(prep.MaxDistinct, 1, 256);
        int distinctChecked = 0;
        for (int q = 0; q < kept; q++)
        {
            int sc = topScores[q];
            if (sc > prep.ScoreCeiling) break;
            if (sc > 0 && prep.Accept != null)
            {
                if (distinctChecked >= maxDistinct) break;
                distinctChecked++;
            }
            var slice = topDelta.Slice(q * n, n);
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
            if (sc != 0 && (!HasProducts(y) || prep.Accept?.Invoke(y) == false)) continue;
            if (FieldResidual(y, p).Count(v => v != 0) != sc)
                throw new InvalidDataException("Joint field replay");
            return (y, sc);
        }
        return (prep.X, initErrors);
    }

    internal static (int[] X, int Errors, float Ms)[] JointBatchStep(JointPrepared[] systems, Action? beforeLaunch = null)
    {
        var results = new (int[] X, int Errors, float Ms)[systems.Length];
        Span<int> active = systems.Length <= 64 ? stackalloc int[systems.Length] : new int[systems.Length];
        int m = 0;
        int totalOff = 0, totalTerms = 0, totalRhs = 0, topScoresLen = 0, topDeltaLen = 0;
        for (int s = 0; s < systems.Length; s++)
        {
            var sys = systems[s];
            if (sys.Terms.Length == 0)
            {
                results[s] = (sys.X, sys.Rhs.Count(v => v != 0), 0);
                continue;
            }
            active[m++] = s;
            int keep = Math.Min(sys.Trials, Math.Clamp(Math.Max(sys.MaxDistinct + 16, 48), 48, 256));
            totalOff += sys.Cols + 1;
            totalTerms += sys.Terms.Length;
            totalRhs += 4096;
            topScoresLen += keep;
            topDeltaLen += sys.Cols * keep;
        }
        if (m == 0) return results;

        var buf = tlsJointBuffers ??= new JointHostBuffers();
        JointHostBuffers.Ensure(ref buf.Primes, m);
        JointHostBuffers.Ensure(ref buf.Rows, m);
        JointHostBuffers.Ensure(ref buf.Cols, m);
        JointHostBuffers.Ensure(ref buf.Sides, m);
        JointHostBuffers.Ensure(ref buf.Trials, m);
        JointHostBuffers.Ensure(ref buf.Passes, m);
        JointHostBuffers.Ensure(ref buf.Keep, m);
        JointHostBuffers.Ensure(ref buf.Seeds, m);
        JointHostBuffers.Ensure(ref buf.ScoreStarts, m);
        JointHostBuffers.Ensure(ref buf.DeltaStarts, m);
        JointHostBuffers.Ensure(ref buf.TopCounts, m);
        JointHostBuffers.Ensure(ref buf.AllOff, totalOff);
        JointHostBuffers.Ensure(ref buf.AllTerms, Math.Max(1, totalTerms));
        JointHostBuffers.Ensure(ref buf.AllRhs, totalRhs);
        JointHostBuffers.Ensure(ref buf.TopScores, topScoresLen);
        JointHostBuffers.Ensure(ref buf.TopDelta, topDeltaLen);

        int offCur = 0, termCur = 0, rhsCur = 0, scoreCur = 0, deltaCur = 0;
        for (int k = 0; k < m; k++)
        {
            var sys = systems[active[k]];
            int keep = Math.Min(sys.Trials, Math.Clamp(Math.Max(sys.MaxDistinct + 16, 48), 48, 256));
            buf.Primes[k] = sys.P;
            buf.Rows[k] = 4096;
            buf.Cols[k] = sys.Cols;
            buf.Sides[k] = 1;
            buf.Trials[k] = sys.Trials;
            buf.Passes[k] = 2;
            buf.Keep[k] = keep;
            buf.Seeds[k] = sys.Seed;
            sys.Offsets.CopyTo(buf.AllOff, offCur);
            sys.Terms.CopyTo(buf.AllTerms, termCur);
            sys.Rhs.CopyTo(buf.AllRhs, rhsCur);
            buf.ScoreStarts[k] = scoreCur;
            buf.DeltaStarts[k] = deltaCur;
            offCur += sys.Cols + 1;
            termCur += sys.Terms.Length;
            rhsCur += 4096;
            scoreCur += keep;
            deltaCur += sys.Cols * keep;
        }

        beforeLaunch?.Invoke();

        float batchMs;
        fixed (int* pPrimes = buf.Primes, pRows = buf.Rows, pCols = buf.Cols, pSides = buf.Sides,
               pTrials = buf.Trials, pPasses = buf.Passes, pKeep = buf.Keep)
        fixed (uint* pSeeds = buf.Seeds)
        fixed (int* pOff = buf.AllOff, pTerms = buf.AllTerms, pScores = buf.TopScores, pCounts = buf.TopCounts)
        fixed (byte* pRhs = buf.AllRhs, pDelta = buf.TopDelta)
        {
            int rc = MatrixMath.FieldKernels.FieldModesTop(m, pPrimes, pRows, pCols, pSides, pTrials, pPasses,
                pKeep, pSeeds, pOff, pTerms, pRhs, pDelta, pScores, pCounts, out batchMs);
            if (rc != 0) throw new InvalidOperationException($"CUDA joint batch solve failed ({rc})");
        }
        float perMs = batchMs / m;
        int[] activeArr = active[..m].ToArray();
        int[] keeps = buf.Keep;
        int[] scoreStarts = buf.ScoreStarts;
        int[] deltaStarts = buf.DeltaStarts;
        int[] topCounts = buf.TopCounts;
        int[] topScores = buf.TopScores;
        byte[] topDelta = buf.TopDelta;
        if (m == 1)
        {
            int idx = activeArr[0];
            var sys = systems[idx];
            var (y, err) = ReplayJointTop(sys, topDelta.AsSpan(0, sys.Cols * keeps[0]), topScores.AsSpan(0, keeps[0]), topCounts[0]);
            results[idx] = (y, err, perMs);
        }
        else
        {
            Parallel.For(0, m, k =>
            {
                int idx = activeArr[k];
                var sys = systems[idx];
                int kp = keeps[k];
                var (y, err) = ReplayJointTop(sys,
                    topDelta.AsSpan(deltaStarts[k], sys.Cols * kp),
                    topScores.AsSpan(scoreStarts[k], kp),
                    topCounts[k]);
                results[idx] = (y, err, perMs);
            });
        }
        return results;
    }

    // One leg per distinct product or signed orbit. Holding the other
    // two fixed makes this an exact linear system even for mixed modes.
    // Each column collects all coincident images before reducing modulo p.
    private static (int[] X, int Errors, float Ms) JointStep(int[] x, int p, int[] starts,
        int[] axes, int[][]? images, int seed, int trials, int[]?[][]? blocks = null, Func<int[], bool>? accept = null, int maxDistinct = 24) =>
        JointBatchStep([PrepareJoint(x, p, starts, axes, images, seed, trials, blocks, accept, maxDistinct)])[0];

    internal sealed partial class LiveDefect
    {
        public long JointTried { get; set; }
        public long JointEscapes { get; set; }
        public long JointScreened { get; set; }
        public long JointExactWindows { get; set; }
        public long JointExactViable { get; set; }
        public long JointExactFirstPassViable { get; set; }
        public long JointExactRawFirstPassViable { get; set; }
        public long JointExactSeededFirstPassViable { get; set; }
        public long JointExactDispatchedFirstPassViable { get; set; }
        public long JointExactRotatedPassViable { get; set; }
        public long JointExactLuTried { get; set; }
        public long JointExactLuConsistent { get; set; }
        public long JointExactLuClosures { get; set; }
        public long JointExactLuDrops { get; set; }
        public long JointExactExchanged { get; set; }
        public long JointExactFallback { get; set; }
        public long JointExploratoryWindows { get; set; }
        public long JointBlockRecruitTried { get; set; }
        public long JointBlockRecruitAccepted { get; set; }
        public long JointBlockRecruitGains { get; set; }
        public long JointBlockRecruitPassGains { get; set; }
        public long JointBlockRecruitErrorGains { get; set; }
        public long JointBlockRecruitParentErrorDrops { get; set; }
        public long JointMultiBlockRecruitTried { get; set; }
        public long JointMultiBlockRecruitGains { get; set; }
        public long JointMultiBlockConfirmedGains { get; set; }
        public long JointMultiBlockPairedClearedGains { get; set; }
        public long JointAll216ClearedGains { get; set; }
        public long JointWitnessEscapes { get; set; }
        public long JointMultiNonlinearTried { get; set; }
        public long JointMultiNonlinearApplied { get; set; }
        public long JointMultiNonlinearStrictCovered { get; set; }
        public long JointMultiNonlinearPartialExploratory { get; set; }
        public long JointMultiNonlinearStillObstructed { get; set; }
        public long JointMultiActualInvisibleCovered { get; set; }
        public long JointMultiExactInvisibleCleared { get; set; }
        public long JointMultiHomogeneousQuiet { get; set; }
        public long JointMultiFullTested { get; set; }
        public long JointMultiFullQuiet { get; set; }
        public long JointMultiNewSpill { get; set; }
        public long JointMultiRatioMismatch { get; set; }
        public long JointMultiAdaptiveTried { get; set; }
        public long JointMultiAdaptiveKept { get; set; }
        public long JointMultiWitnessesBeforeHelper { get; set; }
        public long JointMultiWitnessesCleared { get; set; }
        public long JointMultiWitnessesAfterGpu { get; set; }
        public long JointMultiPostGpuObstructionTested { get; set; }
        public long JointMultiPostGpuUnobstructed { get; set; }
        public long JointAboveCeilingBeforeCuda { get; set; }
        public long JointAboveCeilingAfterCuda { get; set; }
        public long JointReturnedBelowCeiling { get; set; }
        public long JointPrepRecoveries { get; set; }
        public long JointParentErrorDrops { get; set; }
        public long JointRetainedArchiveGains { get; set; }
        public long[] RankJointJobs { get; set; } = new long[8];
        public long[] RankJointParentDrops { get; set; } = new long[8];
        public long[] RankJointRetainedGains { get; set; } = new long[8];
        public long JointOnePassBlocked { get; set; }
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

        private readonly record struct PlannedJointJob(
            int SourceKind, // 0 = Target, 1 = PrimeLane, 2 = Pool
            int Target,
            int P,
            int ParentRank,
            int WidthIdx,
            bool Perturb,
            bool UseQuotient,
            bool Exploratory,
            bool BlockRecruit,
            bool MultiBlockRecruit,
            long CutTurn,
            Entry Parent,
            LiveState.PrimeLane? PrimeLane,
            int Seed);

        private sealed class PreparedJointBatch
        {
            internal required int Rank;
            internal required int RequestedCount;
            internal required PlannedJointJob[] Jobs;
            internal required (int JobIdx, int P, int ParentRank, Entry Parent, LiveState.PrimeLane? PrimeLane,
                int[] X, int[] Starts, int[] Axes, int[]?[][]? Blocks, Func<int[], bool>? Accept, Random Rng, int Best, int[]? Winner,
                int[]? StructWinner, int StructErrors)[] ActiveStates;
            internal required bool[] Alive;
            internal required bool[] Escaped;
            internal required bool[] Screened;
            internal required bool[] ExactMode;
            internal required bool[] ExactViable;
            internal required bool[] ExactFirstPassViable;
            internal required bool[] ExactRawFirstPassViable;
            internal required bool[] ExactSeededFirstPassViable;
            internal required bool[] ExactDispatchedFirstPassViable;
            internal required bool[] ExactExchanged;
            internal required bool[] ExactFallback;
            internal required bool[] ExploratoryMode;
            internal required bool[] BlockRecruitMode;
            internal required bool[] MultiBlockRecruitMode;
            internal required bool[] BlockRecruitUnapplied;
            internal required bool[] ParentFourLawClean;
            internal required bool[] OnePassBlocked;
            internal required bool[] WitnessEscaped;
            internal required bool[] MultiNonlinearTried;
            internal required bool[] MultiNonlinearApplied;
            internal required bool[] MultiNonlinearStrictCovered;
            internal required bool[] MultiNonlinearStillObstructed;
            internal required int[] MultiActualInvisibleCovered;
            internal required int[] MultiExactInvisibleCleared;
            internal required LiveState.NonlinearCoverageMetrics[] MultiCoverage;
            internal required int[] MultiWitnessesBeforeHelper;
            internal required int[] MultiWitnessesCleared;
            internal required (int Cell, int Weight)[][][] MultiBaseWitnesses;
            internal required int[][]? MultiBlockTargets;
            internal required int[][]? MultiBlockProtected;
            internal required int[] LiveMap;
            internal required JointPrepared[] Pass0Preps;
        }

        private readonly Task<PreparedJointBatch>?[] stagedJoint = new Task<PreparedJointBatch>?[2];
        internal bool LowerRankRotation { get; set; }

        internal bool JointPreparing(int slot) =>
            (uint)slot < 2 && stagedJoint[slot] is { IsCompleted: false };

        internal void DrainStagedJoint()
        {
            for (int s = 0; s < 2; s++)
            {
                if (stagedJoint[s] is { } task)
                {
                    stagedJoint[s] = null;
                    task.GetAwaiter().GetResult();
                }
            }
        }

        private (int RequestedCount, PlannedJointJob[] Jobs) PlanJointJobsReadOnly(
            int rank, int seed, int batchSize, IReadOnlyList<LiveState.PrimeLane>? feasibleLanes, int slotBias = 0)
        {
            int count = Math.Clamp(batchSize, 1, 8);
            var pickedLanes = count > 1 && feasibleLanes != null ? new HashSet<LiveState.PrimeLane>(count) : null;
            var pickedTargets = count > 1 ? new HashSet<int>(count) : null;
            var jobs = new List<PlannedJointJob>(count);

            long simTried = JointTried + slotBias * 4;
            long sim47 = Joint47;
            long simPrime = JointPrimeSelected + (LowerRankRotation ? 0 : slotBias);
            long simPoolTurn = JointPoolTurn + slotBias;

            for (int s = 0; s < count; s++)
            {
                int itemSeed = s == 0 ? seed : unchecked(seed + s * 1000000007) & int.MaxValue;
                var rng = new Random(itemSeed);
                int sourceKind, target = -1, p = 7, parentRank = rank, widthIdx;
                bool perturb, useQuotient, exploratory = false, blockRecruit = false, multiBlockRecruit = false;
                long slotTurn = simTried++, cutTurn;
                long srcMod = slotTurn & 3;
                long src8 = slotTurn & 7;
                long src16 = slotTurn & 15;
                Entry parent;
                LiveState.PrimeLane? primeLane = null;
                // Reallocate live Rank-47 joint share when feasibleLanes are present:
                // Targets 6.25% (1/16, down from 50%), PrimeLanes 68.75% (11/16), Pool 25% (4/16);
                // below R47: PrimeLanes 87.5% (7/8) in --skip-47 LowerRankRotation (avoiding R46-only pool waste), 75% otherwise.
                bool pickTarget = !LowerRankRotation && rank == 47 && Targets.Length > 0 &&
                    (feasibleLanes == null ? (srcMod & 1) == 0 : src16 == 0);
                bool pickPrime = feasibleLanes != null && !pickTarget &&
                    (rank == 47 ? src16 <= 11 : LowerRankRotation ? src8 != 7 : srcMod != 3);
                if (pickTarget)
                {
                    sourceKind = 0;
                    long visit = sim47++;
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
                }
                else if (pickPrime)
                {
                    bool reserveTopFrontier = s <= 2 && (slotTurn & 3) == 1;
                    LiveState.PrimeLane? SelectLane(bool topOnly) => feasibleLanes!
                        .Where(l => (pickedLanes == null || !pickedLanes.Contains(l)) &&
                            l.Rank <= rank && (rank - l.Rank) % 2 == 0 &&
                            l.FeasibleBest.Length == l.Rank * Width &&
                            (!topOnly || l.IsPriorityFrontier || l.FeasibleErrors <= 20 ||
                             (l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient == 0 && l.BlockBestErrors is > 0 and <= 72)) &&
                            (l.FeasibleErrors is > 0 and <= 44 ||
                             (l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient == 0 && l.BlockBestErrors is > 0 and <= 72)))
                        .MinBy(l => (l.JointVisits / l.FrontierWeight,
                            l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient == 0 ? 0 : 1,
                            l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient < l.FeasibleDeficientBlocks ? 0 : 1,
                            l.IsPriorityFrontier ? 0 : 1,
                            l.P == 13 ? 1 : 0,
                            l.FeasibleErrors + l.FeasibleCrossFloor));
                    if (LowerRankRotation)
                    {
                        primeLane = LiveState.LowerRepairLane(feasibleLanes!, simPrime, pickedLanes, sat: false);
                    }
                    else primeLane = reserveTopFrontier ? (SelectLane(true) ?? SelectLane(false)) : SelectLane(false);
                    if (primeLane != null)
                    {
                        sourceKind = 1;
                        pickedLanes?.Add(primeLane);
                        long primeTurn = simPrime++;
                        long jv = primeLane.JointVisits;
                        parentRank = primeLane.Rank;
                        p = primeLane.P;
                        widthIdx = (int)(((jv / 6) + jv) & 3);
                        perturb = (((jv / 12) + jv) & 1) == 1;
                        useQuotient = true;
                        // Orthogonalize recruitment schedule against jv % 6 and use an independent
                        // RecruitParentCursor so all distinct champion slots receive recruitment.
                        bool wantRecruit = primeLane.NeedsBlockOrSpanRecruit &&
                            (primeLane.StagnantJointStreak >= 12
                                ? ((jv + primeTurn) & 1) == 0
                                : (LowerRankRotation ? ((jv / 6) + jv) : primeTurn + jv) % 3 == 1);
                        if (wantRecruit)
                        {
                            long rc = primeLane.RecruitParentCursor;
                            (_, _, parent) = primeLane.SelectRecruitParentEntry(rc);
                            blockRecruit = true;
                            multiBlockRecruit = primeLane.StagnantJointStreak >= 8 || ((rc + primeTurn) % 3 == 0);
                        }
                        else
                        {
                            (_, _, parent) = primeLane.SelectFeasibleParentEntry(jv);
                        }
                        bool parentIsSpanPassingClean =
                            (primeLane.BlockBestDeficient == 0 && primeLane.BlockBestSpanDeficient == 0 &&
                             parent.Errors == primeLane.BlockBestErrors && parent.Errors <= LiveState.BlockErrorCeiling(parentRank)) ||
                            (primeLane.CleanBest.Length == parentRank * Width &&
                             parent.Errors == primeLane.CleanBestErrors && parent.Errors <= LiveState.CleanErrorCeiling(parentRank));
                        exploratory = !blockRecruit &&
                            ((!parentIsSpanPassingClean && LowerRankRotation && parent.Errors > 44) ||
                             ((primeTurn + (jv >> 2) + (jv >> 4)) & 3) == 3);
                        cutTurn = jv;
                    }
                    else
                    {
                        var pool = Pool(7, rank);
                        var all = pool.Archive.Concat(pool.Starts).Where(e => e.Errors > 0).ToArray();
                        var parents = all.Where(e => e.Errors <= 64).ToArray();
                        if (parents.Length == 0) parents = all.OrderBy(e => e.Errors).Take(4).ToArray();
                        if (parents.Length == 0) continue;
                        sourceKind = 2;
                        long pt = simPoolTurn++;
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
                    sourceKind = 2;
                    long pt = simPoolTurn++;
                    parent = parents[rng.Next(parents.Length)];
                    widthIdx = (int)(pt & 3);
                    perturb = ((pt >> 2) & 1) == 1;
                    useQuotient = ((pt >> 3) & 1) == 0;
                    cutTurn = pt;
                }
                jobs.Add(new(sourceKind, target, p, parentRank, widthIdx, perturb, useQuotient, exploratory, blockRecruit, multiBlockRecruit, cutTurn, parent, primeLane, itemSeed));
            }
            return (count, [.. jobs]);
        }

        private static PreparedJointBatch BuildPreparedJointBatch(int rank, int requestedCount, PlannedJointJob[] jobs, int trials)
        {
            int m = jobs.Length;
            var activeStates = new (int JobIdx, int P, int ParentRank, Entry Parent, LiveState.PrimeLane? PrimeLane,
                int[] X, int[] Starts, int[] Axes, int[]?[][]? Blocks, Func<int[], bool>? Accept, Random Rng, int Best, int[]? Winner,
                int[]? StructWinner, int StructErrors)[m];
            bool[] alive = new bool[m];
            bool[] escaped = new bool[m];
            bool[] screened = new bool[m];
            bool[] exactMode = new bool[m];
            bool[] exactViable = new bool[m];
            bool[] exactFirstPassViable = new bool[m];
            bool[] exactRawFirstPassViable = new bool[m];
            bool[] exactSeededFirstPassViable = new bool[m];
            bool[] exactDispatchedFirstPassViable = new bool[m];
            bool[] exactExchanged = new bool[m];
            bool[] exactFallback = new bool[m];
            bool[] exploratoryMode = new bool[m];
            bool[] blockRecruitMode = new bool[m];
            bool[] multiBlockRecruitMode = new bool[m];
            bool[] blockRecruitUnapplied = new bool[m];
            bool[] parentFourLawCleanArr = new bool[m];
            bool[] onePassBlocked = new bool[m];
            bool[] witnessEscaped = new bool[m];
            bool[] multiNonlinearTried = new bool[m];
            bool[] multiNonlinearApplied = new bool[m];
            bool[] multiNonlinearStrictCovered = new bool[m];
            bool[] multiNonlinearStillObstructed = new bool[m];
            int[] multiActualInvisibleCovered = new int[m];
            int[] multiExactInvisibleCleared = new int[m];
            var multiCoverage = new LiveState.NonlinearCoverageMetrics[m];
            int[] multiWitnessesBeforeHelper = new int[m];
            int[] multiWitnessesCleared = new int[m];
            var multiBaseWitnesses = new (int Cell, int Weight)[m][][];
            int[][] multiBlockTargets = new int[m][];
            int[][] multiBlockProtected = new int[m][];

            static ulong ToMask(ReadOnlySpan<int> ids)
            {
                ulong bits = 0;
                for (int i = 0; i < ids.Length; i++) bits |= 1UL << ids[i];
                return bits;
            }

            static int[] FromMask(ulong mask)
            {
                int[] ids = new int[BitOperations.PopCount(mask)];
                int pos = 0;
                for (ulong b = mask; b != 0; b &= b - 1)
                    ids[pos++] = BitOperations.TrailingZeroCount(b);
                return ids;
            }

            static bool TryExchangeViable(Entry parent, int p, int n, ulong baseMask, LiveState.QuotientProfile prof,
                LiveState.PrimeLane lane, Random rng, int maxSwaps, out ulong viableMask)
            {
                viableMask = 0;
                ulong full = n == 64 ? ulong.MaxValue : (1UL << n) - 1;
                ulong outside = full & ~baseMask;
                if (baseMask == 0 || outside == 0 || maxSwaps <= 0) return false;
                Span<int> inBits = stackalloc int[BitOperations.PopCount(baseMask)];
                Span<int> outBits = stackalloc int[BitOperations.PopCount(outside)];
                int inCount = 0, outCount = 0;
                for (ulong b = baseMask; b != 0; b &= b - 1) inBits[inCount++] = BitOperations.TrailingZeroCount(b);
                for (ulong b = outside; b != 0; b &= b - 1) outBits[outCount++] = BitOperations.TrailingZeroCount(b);
                for (int i = 1; i < outCount; i++)
                {
                    int ot = outBits[i], ok = 8 * prof.ResidualRowTouch[ot] + prof.Touch[ot], j = i - 1;
                    while (j >= 0 && 8 * prof.ResidualRowTouch[outBits[j]] + prof.Touch[outBits[j]] < ok)
                    { outBits[j + 1] = outBits[j]; j--; }
                    outBits[j + 1] = ot;
                }
                int addPool = Math.Min(outCount, Math.Max(6, outCount / 2));
                for (int s = 0; s < maxSwaps; s++)
                {
                    int drop = inBits[rng.Next(inCount)];
                    int add = outBits[rng.Next(addPool)];
                    ulong cand = (baseMask & ~(1UL << drop)) | (1UL << add);
                    if (lane.SeenRecentWindow(cand)) continue;
                    if (!Screen(parent, p, cand, out _))
                    {
                        viableMask = cand;
                        return true;
                    }
                }
                return false;
            }

            void PrepareJob(int k)
            {
                var job = jobs[k];
                var rng = new Random(job.Seed ^ 0x5bd1e995);
                int p = job.P, parentRank = job.ParentRank;
                var parent = job.Parent;
                var primeLane = job.PrimeLane;
                int desiredWidth = 12 + 4 * job.WidthIdx;
                int cell = parent.Support[rng.Next(parent.Errors)] >> 8;
                int[] ids;
                ulong mask;
                if (primeLane != null)
                {
                    if (job.BlockRecruit)
                    {
                        int[] srcX = Array.ConvertAll(parent.Factors, v => (int)v);
                        if (job.MultiBlockRecruit &&
                            LiveState.TryCreateMultiBlockRecruitProposal(srcX, p, primeLane.BasisInv, rng.Next(),
                                out int[] mRecX, out int[] mTargets, out int[] mProtectedExact,
                                out bool mUnapplied, out ulong mMask, out int[] mWinIds))
                        {
                            if (!LiveState.FullFeasible(mRecX, p))
                            {
                                (mRecX, _, _) = LiveState.AbsorbAndRefill(mRecX, p);
                                if (mProtectedExact.Length > 0 && !LiveState.BlocksAreExact(mRecX, p, mProtectedExact))
                                    mProtectedExact = mProtectedExact.Where(eb => LiveState.BlocksAreExact(mRecX, p, [eb])).ToArray();
                            }
                            if (mTargets.Length >= 2 && mTargets.All(tb =>
                                LiveState.ActiveProductsOnBlock(mRecX, tb) >= 7 &&
                                LiveState.BlockHasFullLocalSpan(mRecX, p, tb)))
                            {
                                blockRecruitMode[k] = true;
                                multiBlockRecruitMode[k] = true;
                                blockRecruitUnapplied[k] = mUnapplied;
                                multiBlockTargets[k] = mTargets;
                                multiBlockProtected[k] = mProtectedExact;
                                int[] recStarts = mWinIds.Select(t => t * Width).ToArray();
                                var lockedTeamMap = mMask != 0
                                    ? (mProtectedExact.Length > 0
                                        ? LiveState.BuildLockedMultiBlockMask48([.. mTargets, .. mProtectedExact])
                                        : LiveState.BuildLockedMultiBlockMask48(mTargets))
                                    : null;
                                var recBlocks = new int[]?[mWinIds.Length][];
                                if (mProtectedExact.Length > 0)
                                {
                                    var lockedExactMap = LiveState.BuildLockedMultiBlockMask48(mProtectedExact);
                                    for (int w = 0; w < mWinIds.Length; w++)
                                        recBlocks[w] = mMask != 0 && ((mMask >> mWinIds[w]) & 1UL) != 0 ? lockedTeamMap! : lockedExactMap;
                                }
                                else if (lockedTeamMap != null)
                                {
                                    for (int w = 0; w < mWinIds.Length; w++)
                                        if (((mMask >> mWinIds[w]) & 1UL) != 0)
                                            recBlocks[w] = lockedTeamMap;
                                }
                                var recAxes = LiveState.SelectBlockAwareJointAxes(mRecX, p, mWinIds, recBlocks, rng);
                                bool[] targetHadFullSpan = mTargets.Select(tb => LiveState.BlockHasFullLocalSpan(mRecX, p, tb)).ToArray();
                                int[] keptProtected = mProtectedExact;
                                int[] targetSet = mTargets;
                                bool guardPairedAndRankSum = mMask == 0;
                                var laneBasisForRec = mUnapplied ? null : primeLane.BasisInv;
                                var initRecSub = guardPairedAndRankSum ? LiveState.Evaluate216(mRecX, p, laneBasisForRec) : default;
                                int capPaired = initRecSub.PairedDeficientBlocks;
                                int capRankSum = initRecSub.LocalRankSumDeficientBlocks;
                                if (guardPairedAndRankSum && initRecSub.DeficientBlocks == 0 && initRecSub.SpanDeficientBlocks == 0 &&
                                    capPaired == 0 && capRankSum == 0)
                                    parentFourLawCleanArr[k] = true;
                                Func<int[], bool> mAccept = cand =>
                                {
                                    for (int ti = 0; ti < targetSet.Length; ti++)
                                    {
                                        if (LiveState.ActiveProductsOnBlock(cand, targetSet[ti]) < 7) return false;
                                        if (targetHadFullSpan[ti] && !LiveState.BlockHasFullLocalSpan(cand, p, targetSet[ti])) return false;
                                    }
                                    if (keptProtected.Length > 0 && !LiveState.BlocksAreExact(cand, p, keptProtected))
                                        return false;
                                    if (!LiveState.FullFeasible(cand, p)) return false;
                                    if (guardPairedAndRankSum)
                                    {
                                        LiveState.Evaluate216FastGate(cand, p, laneBasisForRec, out int dOut, out int sOut);
                                        if (dOut > 0 || sOut > 0) return false;
                                        var cSub = LiveState.Evaluate216(cand, p, laneBasisForRec);
                                        if (cSub.PairedDeficientBlocks > capPaired || cSub.LocalRankSumDeficientBlocks > capRankSum)
                                            return false;
                                    }
                                    return true;
                                };
                                activeStates[k] = (k, p, parentRank, parent, primeLane, mRecX, recStarts, recAxes, recBlocks, mAccept, rng, -1, null, null, 4097);
                                alive[k] = true;
                                return;
                            }
                        }

                        bool strassenMode = (job.CutTurn & 3) != 3;
                        if (LiveState.TryCreateBlockRecruitProposal(srcX, p, primeLane.BasisInv, rng.Next(), strassenMode,
                            out int[] recX, out int recBlockId, out bool unappliedFrame, out ulong recMask, out int[] recWinIds))
                        {
                            if (!LiveState.FullFeasible(recX, p))
                                (recX, _, _) = LiveState.AbsorbAndRefill(recX, p);
                            if (LiveState.ActiveProductsOnBlock(recX, recBlockId) >= 7)
                            {
                                blockRecruitMode[k] = true;
                                blockRecruitUnapplied[k] = unappliedFrame;
                                int[] recStarts = recWinIds.Select(t => t * Width).ToArray();
                                int[]?[][]? recBlocks = null;
                                if (recMask != 0)
                                {
                                    var lockedMap = LiveState.BuildLockedBlockMask48(recBlockId);
                                    recBlocks = new int[]?[recWinIds.Length][];
                                    for (int w = 0; w < recWinIds.Length; w++)
                                        if (((recMask >> recWinIds[w]) & 1UL) != 0)
                                            recBlocks[w] = lockedMap;
                                }
                                var recAxes = LiveState.SelectBlockAwareJointAxes(recX, p, recWinIds, recBlocks, rng);
                                int lockedBlock = recBlockId;
                                bool recHadFullSpan = LiveState.BlockHasFullLocalSpan(recX, p, lockedBlock);
                                bool guardPairedSingle = recMask == 0;
                                var laneBasisSingle = unappliedFrame ? null : primeLane.BasisInv;
                                var initSingleSub = guardPairedSingle ? LiveState.Evaluate216(recX, p, laneBasisSingle) : default;
                                int capSinglePaired = initSingleSub.PairedDeficientBlocks;
                                int capSingleRankSum = initSingleSub.LocalRankSumDeficientBlocks;
                                if (guardPairedSingle && initSingleSub.DeficientBlocks == 0 && initSingleSub.SpanDeficientBlocks == 0 &&
                                    capSinglePaired == 0 && capSingleRankSum == 0)
                                    parentFourLawCleanArr[k] = true;
                                Func<int[], bool> recAccept = cand =>
                                {
                                    if (LiveState.ActiveProductsOnBlock(cand, lockedBlock) < 7) return false;
                                    if (recHadFullSpan && !LiveState.BlockHasFullLocalSpan(cand, p, lockedBlock)) return false;
                                    if (!LiveState.FullFeasible(cand, p)) return false;
                                    if (guardPairedSingle)
                                    {
                                        LiveState.Evaluate216FastGate(cand, p, laneBasisSingle, out int dOut, out int sOut);
                                        if (dOut > 0 || sOut > 0) return false;
                                        var cSub = LiveState.Evaluate216(cand, p, laneBasisSingle);
                                        if (cSub.PairedDeficientBlocks > capSinglePaired || cSub.LocalRankSumDeficientBlocks > capSingleRankSum)
                                            return false;
                                    }
                                    return true;
                                };
                                activeStates[k] = (k, p, parentRank, parent, primeLane, recX, recStarts, recAxes, recBlocks, recAccept, rng, -1, null, null, 4097);
                                alive[k] = true;
                                return;
                            }
                        }
                    }

                    var prof = LiveState.GetQuotientProfile(null, null, p, parent, primeLane.BasisInv);
                    int parentBound = Math.Max(prof.ThreeModeBound, prof.AncestorMinDrops);
                    bool parentFourLawClean = prof.Sub216.DeficientBlocks == 0 && prof.Sub216.SpanDeficientBlocks == 0 &&
                        prof.Sub216.PairedDeficientBlocks == 0 && prof.Sub216.LocalRankSumDeficientBlocks == 0;
                    parentFourLawCleanArr[k] = parentFourLawClean;
                    // Switch directly to exploratory descent when recruitment fell through on an already-covered
                    // parent above ceiling or when the parent's exact single-step bound exceeds max window width 24.
                    bool forceExploratory = (!parentFourLawClean && job.Exploratory) ||
                        (parentFourLawClean && ((job.CutTurn + k) & 3) == 3) ||
                        (job.BlockRecruit && parent.Errors > (parentFourLawClean ? LiveState.CleanErrorCeiling(parentRank) : 36)) ||
                        parentBound > Math.Min(parentRank, 24);
                    if (forceExploratory)
                    {
                        exploratoryMode[k] = true;
                        ids = LiveState.SelectQuotientWindowCore(prof, p, desiredWidth, rng, out int coverBound, diversify: false);
                        if (job.WidthIdx >= 2 && coverBound > ids.Length && coverBound <= Math.Min(24, parentRank))
                            ids = LiveState.SelectQuotientWindowCore(prof, p, Math.Min(24, coverBound), rng, out _, diversify: false);
                        mask = ToMask(ids);
                        for (int retry = 0; retry < 3 && primeLane.SeenRecentWindow(mask); retry++)
                        {
                            ids = LiveState.SelectQuotientWindowCore(prof, p, ids.Length, rng, out _, diversify: true);
                            mask = ToMask(ids);
                        }
                        primeLane.RememberWindow(mask);
                    }
                    else
                    {
                        exactMode[k] = true;
                        int wIdx = primeLane.SelectExactWidthIndex(job.WidthIdx, job.CutTurn, parentBound);
                        int wSize = Math.Min(parentRank, Math.Max(12 + 4 * wIdx, parentBound));
                        ids = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out int coverBound, diversify: false);
                        int reqWidth = Math.Max(parentBound, coverBound);
                        if (reqWidth > ids.Length && reqWidth <= Math.Min(24, parentRank))
                        {
                            wIdx = Math.Max(wIdx, Math.Clamp((reqWidth - 9) / 4, 0, 3));
                            wSize = Math.Min(parentRank, Math.Max(12 + 4 * wIdx, reqWidth));
                            ids = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: false);
                        }
                        mask = ToMask(ids);
                        bool belowKnownBound = parentBound >= 1 && wSize < parentBound;
                        bool firstExcluded = belowKnownBound || Screen(parent, p, mask, out _);
                        bool foundViable = !firstExcluded && !primeLane.SeenRecentWindow(mask);
                        if (!foundViable)
                        {
                            bool throttleMax = belowKnownBound || (wIdx == 3 && primeLane.HasKnownAllExcludedMaxWidth && (job.CutTurn & 7) != 0);
                            int maxRedraws = throttleMax ? 0 : (wIdx < 3 ? 1 : 2);
                            int maxSwaps = throttleMax ? 0 : (wIdx < 3 ? 2 : 4);
                            ulong fallbackMask = !primeLane.SeenRecentWindow(mask) ? mask : 0;
                            for (int r = 0; r < maxRedraws && !foundViable; r++)
                            {
                                var altIds = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: true);
                                ulong altMask = ToMask(altIds);
                                if (primeLane.SeenRecentWindow(altMask)) continue;
                                if (fallbackMask == 0) fallbackMask = altMask;
                                if (!Screen(parent, p, altMask, out _))
                                {
                                    ids = altIds;
                                    mask = altMask;
                                    foundViable = true;
                                }
                            }
                            if (!foundViable && TryExchangeViable(parent, p, parentRank, fallbackMask != 0 ? fallbackMask : mask, prof, primeLane, rng, maxSwaps, out ulong swapped))
                            {
                                mask = swapped;
                                ids = FromMask(mask);
                                foundViable = true;
                                exactExchanged[k] = true;
                            }
                            primeLane.RecordWindowScreen(wIdx, firstExcluded, foundViable);

                            if (!foundViable && wIdx < 3)
                            {
                                wIdx = 3;
                                wSize = Math.Min(parentRank, 24);
                                var escIds = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: false);
                                ulong escMask = ToMask(escIds);
                                bool escBelowBound = parentBound >= 1 && wSize < parentBound;
                                bool escFirstExcl = escBelowBound || Screen(parent, p, escMask, out _);
                                if (!escFirstExcl && !primeLane.SeenRecentWindow(escMask))
                                {
                                    ids = escIds;
                                    mask = escMask;
                                    foundViable = true;
                                }
                                else
                                {
                                    bool throttle24 = escBelowBound || (primeLane.HasKnownAllExcludedMaxWidth && (job.CutTurn & 7) != 0);
                                    int r24 = throttle24 ? 0 : 2;
                                    int s24 = throttle24 ? 0 : 4;
                                    ulong fb24 = !primeLane.SeenRecentWindow(escMask) ? escMask : 0;
                                    for (int r = 0; r < r24 && !foundViable; r++)
                                    {
                                        var alt24 = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: true);
                                        ulong m24 = ToMask(alt24);
                                        if (primeLane.SeenRecentWindow(m24)) continue;
                                        if (fb24 == 0) fb24 = m24;
                                        if (!Screen(parent, p, m24, out _))
                                        {
                                            ids = alt24;
                                            mask = m24;
                                            foundViable = true;
                                        }
                                    }
                                    if (!foundViable && TryExchangeViable(parent, p, parentRank, fb24 != 0 ? fb24 : escMask, prof, primeLane, rng, s24, out ulong sw24))
                                    {
                                        mask = sw24;
                                        ids = FromMask(mask);
                                        foundViable = true;
                                        exactExchanged[k] = true;
                                    }
                                    if (!foundViable)
                                    {
                                        if (fb24 == 0)
                                        {
                                            var div24 = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: true);
                                            fb24 = ToMask(div24);
                                        }
                                        mask = fb24;
                                        ids = FromMask(mask);
                                    }
                                }
                                primeLane.RecordWindowScreen(3, escFirstExcl, foundViable);
                            }
                            else if (!foundViable)
                            {
                                if (fallbackMask == 0)
                                {
                                    var divIds = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: true);
                                    fallbackMask = ToMask(divIds);
                                }
                                mask = fallbackMask;
                                ids = FromMask(mask);
                            }
                        }
                        else
                        {
                            primeLane.RecordWindowScreen(wIdx, firstExcluded, foundViable: true);
                        }
                        if (foundViable) exactViable[k] = true;
                        else exactFallback[k] = true;
                        primeLane.RememberWindow(mask);
                    }
                }
                else if (job.UseQuotient)
                {
                    var prof = LiveState.GetQuotientProfile(null, null, p, parent);
                    ids = LiveState.SelectQuotientWindowCore(prof, p, desiredWidth, rng, out _, diversify: false);
                    mask = ToMask(ids);
                    if ((job.CutTurn / 4 + job.CutTurn % 4) % 4 == 0) escaped[k] = true;
                    else if (Screen(parent, p, mask, out _)) { screened[k] = true; return; }
                }
                else
                {
                    int width = Math.Min(desiredWidth, parentRank);
                    int[] order = Enumerable.Range(0, parentRank).ToArray();
                    rng.Shuffle(order);
                    int Touch(int t) => Enumerable.Range(0, 3).Count(a =>
                        parent.Factors[Width * t + 16 * a + ((cell >> (8 - 4 * a)) & 15)] != 0);
                    ids = order.OrderByDescending(Touch).Take(width / 2).Concat(order).Distinct().Take(width).ToArray();
                    mask = ToMask(ids);
                    if ((job.CutTurn / 4 + job.CutTurn % 4) % 4 == 0) escaped[k] = true;
                    else if (Screen(parent, p, mask, out _)) { screened[k] = true; return; }
                }
                int[] x = Array.ConvertAll(parent.Factors, v => (int)v);
                int[] starts = ids.Select(t => t * Width).ToArray();
                var axes = primeLane != null
                    ? LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng)
                    : ids.Select(_ => rng.Next(3)).ToArray();
                bool perturbed = false;

                // Evaluate unperturbed exactRawFirstPassViable BEFORE job.Perturb, donor seeding, or witness escapes.
                if (primeLane != null && exactMode[k])
                {
                    bool okRaw0 = LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out int obs0);
                    for (int attempt = 0; !okRaw0 && attempt < 3; attempt++)
                    {
                        var altAxes = attempt < 2
                            ? LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng)
                            : axes.Select(a => (a + 1) % 3).ToArray();
                        bool okAlt = LiveState.CanCloseAll216InOnePass(x, p, starts, altAxes, null, out int obsAlt);
                        if (okAlt || obsAlt < obs0)
                        {
                            axes = altAxes;
                            obs0 = obsAlt;
                            okRaw0 = okAlt;
                        }
                    }
                    if (okRaw0 && exactViable[k])
                    {
                        exactRawFirstPassViable[k] = true;
                        exactFirstPassViable[k] = true;
                    }
                }

                if (job.Perturb && !(primeLane != null && parentFourLawCleanArr[k] && exactMode[k] && ((job.CutTurn + k) & 1) == 0))
                {
                    for (int i = 0; i < Math.Min(2, starts.Length); i++)
                        for (int a = 0; a < 3; a++) if (a != axes[i])
                        {
                            int pos = starts[i] + 16 * a + ((cell >> (8 - 4 * a)) & 15);
                            if (x[pos] == 0) { x[pos] = rng.Next(1, p); perturbed = true; }
                        }
                }

                if (primeLane != null && exactMode[k])
                {
                    bool okCur0 = LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out int obsCur);
                    if (!okCur0 && exactViable[k] && (job.CutTurn & 3) != 3 &&
                        LiveState.TrySeedExactWindowDonors(x, p, ids, axes, rng, out int[] seededExactX))
                    {
                        var seededAxes = LiveState.SelectBlockAwareJointAxes(seededExactX, p, ids, null, rng);
                        bool okSeeded = LiveState.CanCloseAll216InOnePass(seededExactX, p, starts, seededAxes, null, out int obsSeeded);
                        if (okSeeded || obsSeeded < obsCur)
                        {
                            x = seededExactX;
                            axes = seededAxes;
                            obsCur = obsSeeded;
                            okCur0 = okSeeded;
                            perturbed = true;
                            if (okSeeded)
                            {
                                exactSeededFirstPassViable[k] = true;
                                exactFirstPassViable[k] = true;
                            }
                        }
                    }
                    if (obsCur > 0) onePassBlocked[k] = true;
                }

                // Coordinated multi-product nonlinear two-leg repair across 2-8 distinct support-cover-selected products
                // against up to 20 independent left-null Jacobian witnesses simultaneously, followed by 12-24 disjoint linear helpers.
                // On 0/0/0/0 clean parents in exactMode, keep even turns unperturbed so multi-pass 24-product 0/0/0/0-guarded
                // CUDA linear descent can lower residual errors directly without pre-CUDA perturbation damage.
                bool holdCleanUnperturbed = parentFourLawCleanArr[k] && exactMode[k] && ((job.CutTurn + k) & 1) == 0;
                if (primeLane != null && !holdCleanUnperturbed && (exploratoryMode[k] || onePassBlocked[k]))
                {
                    if (((job.CutTurn + k) & 3) != 0)
                    {
                        multiNonlinearTried[k] = true;
                        bool strictHelpers = ((job.CutTurn + (k >> 1)) & 3) != 0;
                        if (LiveState.TryMultiProductNonlinearRepair(x, p, primeLane.BasisInv, [], rng,
                            out int[] multiNlX, out _, out int[] helperIds, out int[] helperAxes,
                            out int beforeHelperCleared, out int witCleared, out bool stillObs,
                            out var baseWits, out var nlOutcome, out var nlCov,
                            strictSingleLegHelpers: strictHelpers, allowPartialCover: true))
                        {
                            x = multiNlX;
                            perturbed = true;
                            witnessEscaped[k] = true;
                            multiNonlinearApplied[k] = true;
                            multiNonlinearStrictCovered[k] = nlOutcome == LiveState.NonlinearRepairOutcome.StrictFullCover;
                            multiNonlinearStillObstructed[k] = stillObs;
                            multiActualInvisibleCovered[k] = nlCov.ActualContribCovered;
                            multiExactInvisibleCleared[k] = nlCov.ExactCoeffCleared;
                            multiCoverage[k] = nlCov;
                            multiWitnessesBeforeHelper[k] = beforeHelperCleared;
                            multiWitnessesCleared[k] = witCleared;
                            multiBaseWitnesses[k] = baseWits;
                            if (helperIds.Length > 0)
                            {
                                ids = helperIds;
                                starts = ids.Select(t => t * Width).ToArray();
                                axes = helperAxes.Length == helperIds.Length
                                    ? helperAxes
                                    : LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                            }
                        }
                        else if (LiveState.TryApplyWitnessCoupledEscape(x, p, primeLane.BasisInv, [], rng, out int[] fbX, out int fbProd))
                        {
                            x = fbX;
                            perturbed = true;
                            witnessEscaped[k] = true;
                            if (!ids.Contains(fbProd) && ids.Length > 0)
                            {
                                ids[^1] = fbProd;
                                starts[^1] = fbProd * Width;
                                axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                            }
                        }
                    }
                    else if (LiveState.TryApplyWitnessCoupledEscape(x, p, primeLane.BasisInv, [], rng, out int[] escX, out int escProd))
                    {
                        x = escX;
                        perturbed = true;
                        witnessEscaped[k] = true;
                        if (!ids.Contains(escProd) && ids.Length > 0)
                        {
                            ids[^1] = escProd;
                            starts[^1] = escProd * Width;
                            axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                        }
                    }
                }
                else if (primeLane != null && exactMode[k] && ((job.CutTurn + k) & 1) == 1 &&
                    LiveState.TryApplyWitnessCoupledEscape(x, p, primeLane.BasisInv, [], rng, out int[] exEscX, out int exEscProd))
                {
                    x = exEscX;
                    perturbed = true;
                    witnessEscaped[k] = true;
                    if (!ids.Contains(exEscProd) && ids.Length > 0)
                    {
                        ids[^1] = exEscProd;
                        starts[^1] = exEscProd * Width;
                        axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                    }
                }

                // Recheck single-pass reachability immediately before dispatch (after all perturbations / escapes).
                if (primeLane != null && exactMode[k] && exactViable[k] &&
                    LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out _))
                {
                    exactDispatchedFirstPassViable[k] = true;
                }
                Func<int[], bool>? accept = null;
                if (primeLane != null)
                {
                    LiveState.Evaluate216FastGate(x, p, primeLane.BasisInv, out int parentDef, out int parentSpanDef);
                    if (parentDef == 0 && parentSpanDef == 0)
                    {
                        var laneBasis = primeLane.BasisInv;
                        var parentSub = LiveState.Evaluate216(x, p, laneBasis);
                        int capPaired = parentSub.PairedDeficientBlocks;
                        int capRankSum = parentSub.LocalRankSumDeficientBlocks;
                        if (capPaired <= 8)
                        {
                            accept = y =>
                            {
                                if (!LiveState.FullFeasible(y, p)) return false;
                                LiveState.Evaluate216FastGate(y, p, laneBasis, out int dOut, out int sOut);
                                if (dOut > 0 || sOut > 0) return false;
                                var cSub = LiveState.Evaluate216(y, p, laneBasis);
                                return cSub.PairedDeficientBlocks <= capPaired &&
                                    cSub.LocalRankSumDeficientBlocks <= capRankSum;
                            };
                        }
                        else
                        {
                            accept = y =>
                            {
                                if (!LiveState.FullFeasible(y, p)) return false;
                                LiveState.Evaluate216FastGate(y, p, laneBasis, out int dOut, out int sOut);
                                return dOut == 0 && sOut == 0;
                            };
                        }
                    }
                    else if (parentDef < primeLane.FeasibleDeficientBlocks)
                    {
                        var laneBasis = primeLane.BasisInv;
                        int capDef = parentDef;
                        accept = y =>
                        {
                            if (!LiveState.FullFeasible(y, p)) return false;
                            LiveState.Evaluate216FastGate(y, p, laneBasis, out int dOut, out _);
                            return dOut <= capDef;
                        };
                    }
                    else
                    {
                        accept = y => LiveState.FullFeasible(y, p);
                    }
                }
                activeStates[k] = (k, p, parentRank, parent, primeLane, x, starts, axes, null, accept, rng, perturbed ? -1 : parent.Errors, null, null, 4097);
                alive[k] = true;
            }

            if (m == 1) PrepareJob(0);
            else if (m > 1) Parallel.For(0, m, PrepareJob);

            int[] liveMap = Enumerable.Range(0, m).Where(k => alive[k]).ToArray();
            int liveCount = liveMap.Length;
            var pass0Preps = new JointPrepared[liveCount];
            if (liveCount > 0)
            {
                int[] passSeeds = new int[liveCount];
                for (int idx = 0; idx < liveCount; idx++)
                    passSeeds[idx] = activeStates[liveMap[idx]].Rng.Next();

                void BuildPass0(int idx)
                {
                    int k = liveMap[idx];
                    var st = activeStates[k];
                    bool unperturbed = st.Best >= 0;
                    // Track Best strictly against the unperturbed parent score st.Parent.Errors so partial recovery
                    // from a nonlinear perturbation never falsely registers as a parent error drop / JointGain.
                    if (!unperturbed)
                        activeStates[k].Best = st.Parent.Errors;
                    pass0Preps[idx] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, passSeeds[idx], trials,
                        blocks: st.Blocks, accept: st.Accept, knownSparseSupport: unperturbed ? st.Parent.Support : null);
                }
                if (liveCount == 1) BuildPass0(0);
                else Parallel.For(0, liveCount, BuildPass0);
            }

            return new PreparedJointBatch
            {
                Rank = rank,
                RequestedCount = requestedCount,
                Jobs = jobs,
                ActiveStates = activeStates,
                Alive = alive,
                Escaped = escaped,
                Screened = screened,
                ExactMode = exactMode,
                ExactViable = exactViable,
                ExactFirstPassViable = exactFirstPassViable,
                ExactRawFirstPassViable = exactRawFirstPassViable,
                ExactSeededFirstPassViable = exactSeededFirstPassViable,
                ExactDispatchedFirstPassViable = exactDispatchedFirstPassViable,
                ExactExchanged = exactExchanged,
                ExactFallback = exactFallback,
                ExploratoryMode = exploratoryMode,
                BlockRecruitMode = blockRecruitMode,
                MultiBlockRecruitMode = multiBlockRecruitMode,
                BlockRecruitUnapplied = blockRecruitUnapplied,
                ParentFourLawClean = parentFourLawCleanArr,
                OnePassBlocked = onePassBlocked,
                WitnessEscaped = witnessEscaped,
                MultiNonlinearTried = multiNonlinearTried,
                MultiNonlinearApplied = multiNonlinearApplied,
                MultiNonlinearStrictCovered = multiNonlinearStrictCovered,
                MultiNonlinearStillObstructed = multiNonlinearStillObstructed,
                MultiActualInvisibleCovered = multiActualInvisibleCovered,
                MultiExactInvisibleCleared = multiExactInvisibleCleared,
                MultiCoverage = multiCoverage,
                MultiWitnessesBeforeHelper = multiWitnessesBeforeHelper,
                MultiWitnessesCleared = multiWitnessesCleared,
                MultiBaseWitnesses = multiBaseWitnesses,
                MultiBlockTargets = multiBlockTargets,
                MultiBlockProtected = multiBlockProtected,
                LiveMap = liveMap,
                Pass0Preps = pass0Preps,
            };
        }

        internal void StageJointBatch(int slot, int rank, int seed, int batchSize, int trials,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes)
        {
            if ((uint)slot >= 2 || stagedJoint[slot] != null) return;
            var (requestedCount, jobs) = PlanJointJobsReadOnly(rank, seed, batchSize, feasibleLanes, slotBias: slot);
            stagedJoint[slot] = Task.Run(() => BuildPreparedJointBatch(rank, requestedCount, jobs, trials));
        }

        internal (int[]? Hit, double Ms, int P) ConsumeOrRunJointBatch(int slot, int rank, int seed, int batchSize = 4,
            int trials = 2048, IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null)
        {
            if ((uint)slot < 2 && stagedJoint[slot] is { } task)
            {
                stagedJoint[slot] = null;
                var prepBatch = task.GetAwaiter().GetResult();
                if (prepBatch.Rank == rank)
                    return CommitAndExecuteJointBatch(prepBatch, trials, feasibleLanes);
            }
            return JointRepairBatch(rank, seed, batchSize, trials, feasibleLanes);
        }

        internal (int[]? Hit, double Ms, int P) JointRepairBatch(int rank, int seed, int batchSize = 4, int trials = 2048,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null)
        {
            var (requestedCount, jobs) = PlanJointJobsReadOnly(rank, seed, batchSize, feasibleLanes, slotBias: 0);
            var prepBatch = BuildPreparedJointBatch(rank, requestedCount, jobs, trials);
            return CommitAndExecuteJointBatch(prepBatch, trials, feasibleLanes);
        }

        private static void DecayRecentJointWindow(IReadOnlyList<LiveState.PrimeLane> lanes)
        {
            for (int i = 0; i < lanes.Count; i++)
            {
                lanes[i].RecentJointVisits >>= 1;
                lanes[i].RecentJointGains >>= 1;
            }
        }

        private (int[]? Hit, double Ms, int P) CommitAndExecuteJointBatch(PreparedJointBatch batch, int trials,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanesForDecay = null)
        {
            JointTried += batch.RequestedCount;
            var jobs = batch.Jobs;
            for (int k = 0; k < jobs.Length; k++)
            {
                var job = jobs[k];
                if (job.SourceKind == 0 && job.Target >= 0)
                {
                    Joint47++;
                    var tLane = Targets[job.Target];
                    Targets[job.Target] = tLane with { Visits = tLane.Visits + 1 };
                }
                else if (job.SourceKind == 1 && job.PrimeLane != null)
                {
                    JointPrimeSelected++;
                    job.PrimeLane.JointVisits++;
                    job.PrimeLane.RecentJointVisits++;
                    job.PrimeLane.StagnantJointStreak++;
                    if (job.BlockRecruit) job.PrimeLane.RecruitParentCursor++;
                    if ((JointPrimeSelected & 255) == 0 && feasibleLanesForDecay != null)
                        DecayRecentJointWindow(feasibleLanesForDecay);
                }
                else
                {
                    JointPoolSelected++;
                    JointPoolTurn++;
                }
                if (batch.Escaped[k]) JointEscapes++;
                if (batch.Screened[k]) JointScreened++;
                if (batch.ExactMode[k]) JointExactWindows++;
                if (batch.ExactViable[k]) JointExactViable++;
                if (batch.ExactFirstPassViable[k]) JointExactFirstPassViable++;
                if (batch.ExactRawFirstPassViable[k]) JointExactRawFirstPassViable++;
                if (batch.ExactSeededFirstPassViable[k]) JointExactSeededFirstPassViable++;
                if (batch.ExactDispatchedFirstPassViable[k]) JointExactDispatchedFirstPassViable++;
                if (batch.ExactExchanged[k]) JointExactExchanged++;
                if (batch.ExactFallback[k]) JointExactFallback++;
                if (batch.OnePassBlocked[k]) JointOnePassBlocked++;
                if (batch.WitnessEscaped[k]) JointWitnessEscapes++;
                if (batch.MultiNonlinearTried[k]) JointMultiNonlinearTried++;
                if (batch.MultiNonlinearApplied[k])
                {
                    JointMultiNonlinearApplied++;
                    if (batch.MultiNonlinearStrictCovered[k]) JointMultiNonlinearStrictCovered++;
                    else JointMultiNonlinearPartialExploratory++;
                    JointMultiActualInvisibleCovered += batch.MultiActualInvisibleCovered[k];
                    JointMultiExactInvisibleCleared += batch.MultiExactInvisibleCleared[k];
                    var coverage = batch.MultiCoverage[k];
                    JointMultiHomogeneousQuiet += coverage.HomogeneousQuiet;
                    JointMultiFullTested++;
                    if (coverage.FullCheck.Quiet) JointMultiFullQuiet++;
                    if (coverage.FullCheck.NewSpill > 0) JointMultiNewSpill++;
                    if (coverage.FullCheck.RatioMismatch > 0) JointMultiRatioMismatch++;
                    if (coverage.AdaptiveTried) JointMultiAdaptiveTried++;
                    if (coverage.AdaptiveKept) JointMultiAdaptiveKept++;
                    JointMultiWitnessesBeforeHelper += batch.MultiWitnessesBeforeHelper[k];
                    JointMultiWitnessesCleared += batch.MultiWitnessesCleared[k];
                    if (batch.MultiNonlinearStillObstructed[k]) JointMultiNonlinearStillObstructed++;
                }
                if (job.ParentRank is >= 40 and <= 47)
                    RankJointJobs[job.ParentRank - 40]++;
                if (batch.ExploratoryMode[k]) JointExploratoryWindows++;
                if (batch.BlockRecruitMode[k])
                {
                    JointBlockRecruitTried++;
                    if (batch.MultiBlockRecruitMode[k])
                    {
                        JointMultiBlockRecruitTried++;
                        if (job.PrimeLane != null) job.PrimeLane.MultiBlockRecruitVisits++;
                    }
                    if (job.PrimeLane != null) job.PrimeLane.BlockRecruitVisits++;
                }
            }
            if (jobs.Length == 0) return (null, 0, 7);
            var liveMap = batch.LiveMap;
            int liveCount = liveMap.Length;
            if (liveCount == 0) return (null, 0, jobs[0].P);

            var activeStates = batch.ActiveStates;
            bool[] recruitAccepted = new bool[jobs.Length];
            bool[] jobRetainedGain = new bool[jobs.Length];
            bool[] jobErrorGain = new bool[jobs.Length];
            bool[] jobParentErrorDrop = new bool[jobs.Length];
            bool[] jobConfirmedMulti = new bool[jobs.Length];
            bool[] jobPairedClearedMulti = new bool[jobs.Length];
            bool[] jobAll216Cleared = new bool[jobs.Length];
            int[][] preparedStartSnap = new int[jobs.Length][];
            int[] preCudaErrors = new int[jobs.Length];
            foreach (int k in liveMap)
            {
                preparedStartSnap[k] = activeStates[k].X;
                var st0 = activeStates[k];
                bool isPerturbedStart = batch.BlockRecruitMode[k] || batch.WitnessEscaped[k] ||
                    batch.ExactSeededFirstPassViable[k] || !st0.X.AsSpan().SequenceEqual(Array.ConvertAll(st0.Parent.Factors, b => (int)b));
                preCudaErrors[k] = isPerturbedStart ? FieldResidual(st0.X, st0.P).Count(v => v != 0) : st0.Parent.Errors;
                if (st0.PrimeLane != null && preCudaErrors[k] > LiveState.BlockErrorCeiling(st0.ParentRank))
                    JointAboveCeilingBeforeCuda++;
            }

            void TryOfferRecruitOrEscapedCandidate(int k, int[] rawCand, int rawErrors, bool fromGpuPass)
            {
                var st = activeStates[k];
                if (st.PrimeLane == null) return;
                if (batch.BlockRecruitMode[k] && !recruitAccepted[k])
                {
                    recruitAccepted[k] = true;
                    JointBlockRecruitAccepted++;
                }
                int[] laneCand = batch.BlockRecruitMode[k] && batch.BlockRecruitUnapplied[k]
                    ? LiveState.ApplyBasisFrame(rawCand, st.PrimeLane.BasisInv, st.P)
                    : rawCand;
                int laneErr = ReferenceEquals(laneCand, rawCand) && rawErrors >= 0
                    ? rawErrors
                    : FieldResidual(laneCand, st.P).Count(v => v != 0);
                // Count any valid feasible candidate beating its parent in the lane's frame independently before archive retention.
                if (laneErr < st.Parent.Errors)
                    jobParentErrorDrop[k] = true;
                int prevFeasErr = st.PrimeLane.FeasibleErrors;
                int maxCeil = Math.Max(LiveState.CleanErrorCeiling(st.ParentRank),
                    Math.Max(LiveState.BlockErrorCeiling(st.ParentRank),
                        Math.Max(LiveState.CrossErrorCeiling(st.ParentRank), Math.Max(LiveState.RepairErrorCeiling(st.ParentRank), 48))));
                if (st.PrimeLane.FeasibleBest.Length != st.ParentRank * Width || laneErr <= prevFeasErr || laneErr <= maxCeil)
                {
                    LiveState.AcceptJointFeasible(st.PrimeLane, laneCand, laneErr, out bool anyRecord, precheckedFeasible: true);
                    if (anyRecord)
                    {
                        st.StructWinner = laneCand;
                        st.StructErrors = laneErr;
                        activeStates[k] = st;
                        jobRetainedGain[k] = true;
                        if (laneErr < prevFeasErr)
                            jobErrorGain[k] = true;
                        var candSub = LiveState.Evaluate216(laneCand, st.P, st.PrimeLane.BasisInv);
                        if (candSub.DeficientBlocks == 0 && candSub.SpanDeficientBlocks == 0 &&
                            candSub.PairedDeficientBlocks == 0 && candSub.LocalRankSumDeficientBlocks == 0)
                        {
                            jobAll216Cleared[k] = true;
                        }
                        if (batch.BlockRecruitMode[k])
                        {
                            if (fromGpuPass) JointBlockRecruitPassGains++;
                            if (batch.MultiBlockRecruitMode[k] && batch.MultiBlockTargets?[k] is { Length: >= 2 } tSet)
                            {
                                int[] evalCand = rawCand;
                                int[] keptSet = batch.MultiBlockProtected?[k] ?? [];
                                if (tSet.All(tb => LiveState.BlockHasFullLocalSpan(evalCand, st.P, tb)) &&
                                    LiveState.BlocksAreExact(evalCand, st.P, keptSet))
                                {
                                    jobConfirmedMulti[k] = true;
                                    if (candSub.PairedDeficientBlocks == 0)
                                        jobPairedClearedMulti[k] = true;
                                }
                            }
                        }
                    }
                }
            }

            // Offer nonlinearly prepared / polished recruitment or witness-escaped starts directly whenever they already
            // fall within archive retention ceilings, even before (or if untouched by) linear GPU sweeps.
            foreach (int k in liveMap)
            {
                if (!batch.BlockRecruitMode[k] && !batch.WitnessEscaped[k]) continue;
                var st = activeStates[k];
                if (st.PrimeLane == null) continue;
                int[] srcParent = Array.ConvertAll(st.Parent.Factors, b => (int)b);
                int[] cmpParent = batch.BlockRecruitMode[k] && batch.BlockRecruitUnapplied[k]
                    ? LiveState.UnapplyBasisFrame(srcParent, st.PrimeLane.BasisInv, st.P)
                    : srcParent;
                if (!st.X.AsSpan().SequenceEqual(cmpParent) && (st.Accept == null || st.Accept(st.X)))
                    TryOfferRecruitOrEscapedCandidate(k, st.X, -1, fromGpuPass: false);
            }

            bool anyBlockRecruit = false;
            foreach (int k in liveMap) if (batch.BlockRecruitMode[k]) { anyBlockRecruit = true; break; }
            int totalPasses = anyBlockRecruit ? 4 : 3;
            double totalMs = 0;
            for (int pass = 0; pass < totalPasses; pass++)
            {
                int[] passSlots = pass < 3
                    ? liveMap
                    : liveMap.Where(k => batch.BlockRecruitMode[k]).ToArray();
                int pCount = passSlots.Length;
                if (pCount == 0) break;

                if (pass > 0)
                {
                    for (int idx = 0; idx < pCount; idx++)
                    {
                        int k = passSlots[idx];
                        if (batch.ExactMode[k] && batch.ExactViable[k])
                        {
                            var st = activeStates[k];
                            if (LiveState.CanCloseAll216InOnePass(st.X, st.P, st.Starts, st.Axes, st.Blocks, out _))
                                JointExactRotatedPassViable++;
                        }
                    }
                }

                JointPrepared[] preps;
                if (pass == 0)
                {
                    preps = batch.Pass0Preps;
                }
                else
                {
                    preps = new JointPrepared[pCount];
                    int[] passSeeds = new int[pCount];
                    for (int idx = 0; idx < pCount; idx++)
                        passSeeds[idx] = activeStates[passSlots[idx]].Rng.Next();

                    int ComputeScoreCeiling(int k)
                    {
                        bool isLastForSlot = batch.BlockRecruitMode[k] ? pass == 3 : pass == 2;
                        if (!isLastForSlot) return int.MaxValue;
                        var st = activeStates[k];
                        int blockCeil = LiveState.BlockErrorCeiling(st.ParentRank);
                        int cleanCap = Math.Max(blockCeil, Math.Min(LiveState.CleanErrorCeiling(st.ParentRank), Math.Max(blockCeil, st.Parent.Errors - 1)));
                        if (batch.BlockRecruitMode[k])
                            return st.PrimeLane != null && (batch.ParentFourLawClean[k] || st.Parent.Errors > blockCeil) ? cleanCap : blockCeil;
                        if (st.PrimeLane == null) return Math.Max(0, st.Best - 1);
                        if (batch.ParentFourLawClean[k]) return cleanCap;
                        int feasCap = st.PrimeLane.FeasibleBest.Length == 0 ? blockCeil : Math.Max(st.PrimeLane.FeasibleErrors, LiveState.CrossErrorCeiling(st.ParentRank));
                        return Math.Max(st.Best - 1, feasCap);
                    }

                    if (pCount == 1)
                    {
                        int k = passSlots[0];
                        var st = activeStates[k];
                        preps[0] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, passSeeds[0], trials,
                            blocks: st.Blocks, accept: st.Accept, scoreCeiling: ComputeScoreCeiling(k));
                    }
                    else
                    {
                        Parallel.For(0, pCount, idx =>
                        {
                            int k = passSlots[idx];
                            var st = activeStates[k];
                            preps[idx] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, passSeeds[idx], trials,
                                blocks: st.Blocks, accept: st.Accept, scoreCeiling: ComputeScoreCeiling(k));
                        });
                    }
                }

                var solved = JointBatchStep(preps);
                JointSolves += pCount;
                for (int idx = 0; idx < pCount; idx++)
                {
                    int k = passSlots[idx];
                    var st = activeStates[k];
                    var res = solved[idx];
                    JointMs += res.Ms;
                    totalMs += res.Ms;
                    if (LowerGpu is { } budget) budget.JointMs[st.ParentRank - 40] += res.Ms;
                    bool acceptedProposal = !res.X.AsSpan().SequenceEqual(st.X);
                    st.X = res.X;
                    activeStates[k] = st;
                    if (res.Errors == 0)
                    {
                        int[] hitX = batch.BlockRecruitMode[k] && batch.BlockRecruitUnapplied[k] && st.PrimeLane != null
                            ? LiveState.ApplyBasisFrame(st.X, st.PrimeLane.BasisInv, st.P)
                            : st.X;
                        int[] hit = hitX.Chunk(Width).Where(t => HasProducts(t)).SelectMany(t => t).ToArray();
                        return (hit, totalMs, st.P);
                    }
                    if (!batch.BlockRecruitMode[k] && res.Errors < st.Best)
                    {
                        st.Best = res.Errors;
                        st.Winner = st.X;
                        activeStates[k] = st;
                    }
                    if (st.PrimeLane != null && acceptedProposal)
                        TryOfferRecruitOrEscapedCandidate(k, res.X, res.Errors, fromGpuPass: true);
                    st = activeStates[k];
                    for (int i = 0; i < st.Axes.Length; i++) st.Axes[i] = (st.Axes[i] + 1) % 3;
                    activeStates[k] = st;
                }
            }

            // Preserve post-GPU residuals separately from post-LU residuals so both stages are measured independently.
            var postGpuStates = new int[jobs.Length][];
            var postGpuResiduals = new int[jobs.Length][];
            var postGpuErrCounts = new int[jobs.Length];
            var postGpuObs = new (bool Tested, bool Unobstructed)[jobs.Length];
            var luResults = new (bool Tried, bool Consistent, bool Improved, int[]? X, int Err)[jobs.Length];
            void PostProcessJob(int idx)
            {
                int k = liveMap[idx];
                var st = activeStates[k];
                int[] gpuX = st.X;
                int[] pRes = FieldResidual(gpuX, st.P);
                int pErr = pRes.Count(v => v != 0);
                postGpuStates[k] = gpuX;
                postGpuResiduals[k] = pRes;
                postGpuErrCounts[k] = pErr;

                bool zeroInv = pErr > 0 && HasZeroInvisibleResidual(gpuX, st.P, pRes);
                if (batch.MultiNonlinearApplied[k] && zeroInv && pErr <= Math.Max(64, st.Parent.Errors))
                {
                    bool unobs = !LiveState.GetJacobianObstructionWitness(gpuX, st.P, pRes).Obstructed;
                    postGpuObs[k] = (true, unobs);
                }

                bool wantLu = (batch.ExactMode[k] && batch.ExactDispatchedFirstPassViable[k] && pErr <= 64) ||
                    ((batch.ExactMode[k] || batch.MultiNonlinearApplied[k]) && pErr <= 36);
                if (wantLu && zeroInv)
                {
                    bool okLu = LiveState.TrySolveExactWindowLinearClosure(gpuX, st.P, st.Starts, st.Axes, st.Blocks,
                        st.Accept, out int[] luX, out int luErr, out bool linCons);
                    luResults[k] = (true, linCons, okLu, okLu ? luX : null, luErr);
                }
            }
            if (liveCount == 1) PostProcessJob(0);
            else Parallel.For(0, liveCount, PostProcessJob);

            static bool HasZeroInvisibleResidual(int[] x, int prime, int[] res)
            {
                int nProd = x.Length / Width;
                for (int u = 0; u < 4096; u++)
                {
                    if (Mod(res[u], prime) == 0) continue;
                    int i0 = u >> 8, i1 = (u >> 4) & 15, i2 = u & 15;
                    bool has2 = false;
                    for (int t = 0; t < nProd; t++)
                    {
                        int bt = Width * t;
                        int cnt = (Mod(x[bt + i0], prime) != 0 ? 1 : 0) +
                            (Mod(x[bt + 16 + i1], prime) != 0 ? 1 : 0) +
                            (Mod(x[bt + 32 + i2], prime) != 0 ? 1 : 0);
                        if (cnt >= 2) { has2 = true; break; }
                    }
                    if (!has2) return false;
                }
                return true;
            }

            foreach (int k in liveMap)
            {
                var st = activeStates[k];
                int postGpuErr = postGpuErrCounts[k];
                int finalErr = postGpuErr;
                var lu = luResults[k];
                if (lu.Tried)
                {
                    JointExactLuTried++;
                    if (lu.Consistent) JointExactLuConsistent++;
                    if (lu.Improved && lu.X != null)
                    {
                        if (lu.Err == 0)
                        {
                            JointExactLuClosures++;
                            int[] hitX = batch.BlockRecruitMode[k] && batch.BlockRecruitUnapplied[k] && st.PrimeLane != null
                                ? LiveState.ApplyBasisFrame(lu.X, st.PrimeLane.BasisInv, st.P)
                                : lu.X;
                            int[] hit = hitX.Chunk(Width).Where(t => HasProducts(t)).SelectMany(t => t).ToArray();
                            return (hit, totalMs, st.P);
                        }
                        JointExactLuDrops++;
                        finalErr = lu.Err;
                        st.X = lu.X;
                        if (!batch.BlockRecruitMode[k] && lu.Err < st.Best)
                        {
                            st.Best = lu.Err;
                            st.Winner = lu.X;
                        }
                        activeStates[k] = st;
                        if (st.PrimeLane != null)
                            TryOfferRecruitOrEscapedCandidate(k, lu.X, lu.Err, fromGpuPass: true);
                        st = activeStates[k];
                    }
                }

                if (postGpuErr < preCudaErrors[k])
                    JointPrepRecoveries++;

                if (batch.MultiNonlinearApplied[k] && batch.MultiBaseWitnesses[k] is { Length: > 0 } baseW)
                {
                    JointMultiWitnessesAfterGpu += LiveState.CountAnnihilatedWitnesses(baseW, postGpuResiduals[k], st.P);
                    if (postGpuObs[k].Tested)
                    {
                        JointMultiPostGpuObstructionTested++;
                        if (postGpuObs[k].Unobstructed)
                            JointMultiPostGpuUnobstructed++;
                    }
                }

                if (st.PrimeLane != null)
                {
                    int blockCeil = LiveState.BlockErrorCeiling(st.ParentRank);
                    if (finalErr > blockCeil)
                        JointAboveCeilingAfterCuda++;
                    else if (preCudaErrors[k] > blockCeil)
                        JointReturnedBelowCeiling++;

                    if (!jobRetainedGain[k] && st.Parent.Errors > blockCeil && st.PrimeLane.CleanExploreBudget > 0)
                        st.PrimeLane.CleanExploreBudget--;
                }

                bool beatOriginalParent = jobParentErrorDrop[k] || (st.Winner != null && st.Best < st.Parent.Errors);
                if (beatOriginalParent)
                {
                    JointParentErrorDrops++;
                    if (st.ParentRank is >= 40 and <= 47)
                        RankJointParentDrops[st.ParentRank - 40]++;
                }
                if (jobRetainedGain[k])
                {
                    JointRetainedArchiveGains++;
                    if (st.ParentRank is >= 40 and <= 47)
                        RankJointRetainedGains[st.ParentRank - 40]++;
                }

                if (st.PrimeLane != null && jobRetainedGain[k])
                {
                    st.PrimeLane.RecentJointGains++;
                    st.PrimeLane.StagnantJointStreak = 0;
                    if (jobAll216Cleared[k]) JointAll216ClearedGains++;
                    if (batch.BlockRecruitMode[k])
                    {
                        JointBlockRecruitGains++;
                        st.PrimeLane.BlockRecruitGains++;
                        if (jobErrorGain[k]) JointBlockRecruitErrorGains++;
                        if (jobParentErrorDrop[k]) JointBlockRecruitParentErrorDrops++;
                        if (batch.MultiBlockRecruitMode[k])
                        {
                            JointMultiBlockRecruitGains++;
                            st.PrimeLane.MultiBlockRecruitGains++;
                            if (jobConfirmedMulti[k]) JointMultiBlockConfirmedGains++;
                            if (jobPairedClearedMulti[k]) JointMultiBlockPairedClearedGains++;
                        }
                    }
                }
                int target = jobs[k].Target;
                if (target >= 0)
                {
                    var lane = Targets[target];
                    Targets[target] = lane with
                    {
                        Solves = lane.Solves + 3,
                        Leader = st.Winner != null && st.Best < lane.Leader.Errors
                            ? Inspect(Pack(st.Winner), st.Best, [], st.P)
                            : lane.Leader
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
