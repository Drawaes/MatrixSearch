using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    [LibraryImport("matrix_field", EntryPoint = "field_modes_timed")]
    private static partial int FieldModes(int prime, int rows, int cols, int sides, int trials, int passes,
        uint seed, int* offsets, int* terms, byte* rhs, byte* delta, int* scores, out float ms);

    private sealed partial class LiveState
    {
        // Keep a separate best and a restartable trajectory for every origin.
        public sealed class PrimeLane
        {
            public int P { get; init; }
            public int Rank { get; init; }
            public string Origin { get; init; } = "";
            public int[] Best { get; set; } = [];
            public int[] Current { get; set; } = [];
            public int Errors { get; set; }
            public long Visits { get; set; }
            public long Gains { get; set; }
            public long Restarts { get; set; }
            public long LastGain { get; set; }
            public long Reseeds { get; set; }
            public long LastReseed { get; set; }
            public long SatRequests { get; set; }
            public int OrbitErrors { get; set; }
            public int BasisErrors { get; set; }
            public double KernelMs { get; set; }
        }

        public List<PrimeLane> PrimeLanes { get; set; } = [];

        // Compress an orbit residual using a linked row and inverse
        // column shear. Score the sparse tensor first and replay the full
        // factors after each accepted move. This is a change of basis only.
        internal static (int[] X, int Errors) SparseOrbit(int[] x, int p, int initial)
        {
            if (initial is < 1 or > 64 || x.Length % Width != 0 || x.Length/Width is <40 or >47 || x.Any(v => v < 0 || v >= p) || !HasProducts(x))
                throw new InvalidDataException("Invalid orbit start");
            int[] residual = FieldResidual(x, p);
            if (residual.Count(v => v != 0) != initial) throw new InvalidDataException("Orbit error mismatch");
            int errors = initial;
            var delta = new int[4096];
            Span<int> changed = stackalloc int[3 * initial];
            while (errors > 1)
            {
                var ids = Enumerable.Range(0, 4096).Where(i => residual[i] != 0).ToArray();
                int best = errors;
                (int Axis, int I, int J, int Scale) move = default;
                for (int a = 0; a < 3; a++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++) if (i != j)
                            for (int v = 1; v < p; v++)
                            {
                                int row = 10 - 4 * a, col = 8 - 4 * ((a + 2) % 3);
                                int count = 0;
                                foreach (int id in ids)
                                {
                                    bool left = ((id >> row) & 3) == j, right = ((id >> col) & 3) == i;
                                    int u = (i - j) << row, w = (j - i) << col;
                                    if (left) { changed[count++] = id + u; delta[id + u] += v * residual[id]; }
                                    if (right) { changed[count++] = id + w; delta[id + w] -= v * residual[id]; }
                                    if (left && right) { changed[count++] = id + u + w; delta[id + u + w] -= v * v * residual[id]; }
                                }
                                int score = errors;
                                for (int k = 0; k < count; k++)
                                {
                                    int h = changed[k];
                                    if (delta[h] == 0) continue;
                                    if (residual[h] == 0) score++;
                                    if ((residual[h] + delta[h]) % p == 0) score--;
                                    delta[h] = 0;
                                }
                                if (score >= best) continue;
                                best = score;
                                move = (a, i, j, v);
                            }
                if (best == errors) break;
                var y = x.ToArray();
                for (int t = 0; t < x.Length; t += Width)
                    for (int k = 0; k < 4; k++)
                    {
                        int row = t + 16 * move.Axis + k, col = t + 16 * ((move.Axis + 2) % 3) + 4 * k;
                        y[row + 4 * move.I] = Mod(x[row + 4 * move.I] + move.Scale * x[row + 4 * move.J], p);
                        y[col + move.J] = Mod(x[col + move.J] - move.Scale * x[col + move.I], p);
                    }
                x = y;
                residual = FieldResidual(x, p);
                if (residual.Count(v => v != 0) != best) throw new InvalidDataException("Orbit basis replay");
                errors = best;
            }
            return (x, errors);
        }

        private void AddPrime(int p, string name, int[] x, int errors)
        {
            int rank = x.Length / Width;
            if (rank is < 40 or > 47 || rank * Width != x.Length || !HasProducts(x) ||
                x.Any(v => v < 0 || v >= p) || FieldResidual(x, p).Count(v => v != 0) != errors)
                throw new InvalidDataException($"Invalid prime start {name} mod {p}");
            var lane = PrimeLanes.Find(l => l.P == p && l.Rank == rank && l.Origin == name);
            if (lane == null)
            {
                lane = new() { P = p, Rank = rank, Origin = name, Errors = 4097 };
                PrimeLanes.Add(lane);
            }
            if (errors >= lane.Errors) return;
            lane.Current = lane.Best = x;
            lane.Errors = errors;
            lane.LastGain = lane.Visits;
        }

        internal void InitializePrimes()
        {
            InitializeIndependent();
            if (PrimeLanes.Any(l => l.Origin == "allgpu")) return;
            using var zip = ZipFile.OpenRead("proofs/Matrix-rank47-field-controls.zip");
            foreach (int p in new[] { 7, 11, 13 })
                foreach (string name in new[] { "allgpu", "sparse", "groups/D4", "groups/S3xC2", "groups/A4" })
                {
                    using var file = zip.GetEntry($"{name}/p{p}.json")!.Open();
                    using var doc = JsonDocument.Parse(file);
                    var row = doc.RootElement;
                    int[] x = row.GetProperty("factors").Deserialize<int[]>()!;
                    if (row.GetProperty("prime").GetInt32() != p || x.Length != 47 * Width)
                        throw new InvalidDataException("Incompatible prime controls");
                    AddPrime(p, name, x, row.GetProperty("errors").GetInt32());
                    var y = x[..(46 * Width)];
                    AddPrime(p, name, y, FieldResidual(y, p).Count(v => v != 0));
                }
        }

        // Solve one mode against all sixteen fibres. Their coordinates
        // are disjoint, so each fibre can pick its own winning restart.
        internal static (int[] X, int Errors, float Ms) ModeStep(int[] x, int p, int axis, int seed, int trials)
        {
            int rank = x.Length / Width;
            var offsets = new int[rank + 1];
            var terms = new int[256 * rank];
            var rhs = new byte[4096];
            var residual = FieldResidual(x, p);
            int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
            for (int t = 0, k = 0; t < rank; t++)
            {
                for (int h = 0; h < 256; h++)
                {
                    int v = x[t * Width + b + h / 16] * x[t * Width + c + h % 16] % p;
                    if (v != 0) terms[k++] = (h << 8) | (v << 4) | Reciprocal(v, p);
                }
                offsets[t + 1] = k;
            }
            for (int i = 0; i < 16; i++)
                for (int h = 0; h < 256; h++) rhs[i * 256 + h] = (byte)residual[Index47(axis, i, h)];
            var delta = new byte[trials * 16 * rank];
            var scores = new int[trials * 16];
            float ms;
            fixed (int* start = offsets, nz = terms, costs = scores)
            fixed (byte* target = rhs, d = delta)
            {
                int rc = FieldModes(p, 256, rank, 16, trials, 2, (uint)seed, start, nz, target, d, costs, out ms);
                if (rc != 0) throw new InvalidOperationException($"CUDA field mode failed ({rc})");
            }
            int[] y = x.ToArray();
            int expected = 0;
            for (int i = 0; i < 16; i++)
            {
                int best = i;
                for (int j = i + 16; j < scores.Length; j += 16) if (scores[j] < scores[best]) best = j;
                expected += scores[best];
                for (int t = 0; t < rank; t++)
                {
                    int j = Width * t + 16 * axis + i;
                    y[j] = (x[j] + delta[rank * best + t]) % p;
                }
            }
            if (FieldResidual(y, p).Count(v => v != 0) != expected) throw new InvalidDataException("Field mode replay");
            // Independent fibre votes can erase entire legs, even all
            // products. Restore only vanished legs on nonexact proposals.
            if (expected != 0 && !HasProducts(y))
            {
                for (int j=16*axis; j<y.Length; j+=Width)
                    if (!y.AsSpan(j,16).ContainsAnyExcept(0)) x.AsSpan(j,16).CopyTo(y.AsSpan(j,16));
                expected=FieldResidual(y,p).Count(v=>v!=0);
            }
            return (y, expected, ms);
        }

        internal (int[]? Hit, double Ms, double Reward) PrimeStep(int rank, int seed, int trials = 512)
        {
            var lane = ChoosePrime(rank);
            rank = lane.Rank;
            int p = lane.P;
            long visit = lane.Visits++;
            int[] x = lane.Current;
            bool fresh = visit - Math.Max(lane.LastGain, lane.LastReseed) >= 48;
            if (fresh)
            {
                lane.Reseeds++;
                lane.LastReseed = visit;
                x = TraceStart(rank, p, new Random(seed), lane.Reseeds % 4 != 0);
            }
            else if (visit % 6 == 0 && visit - lane.LastReseed >= 12) x = lane.Best;
            if (visit % 6 == 3 && visit - lane.LastReseed >= 12)
            {
                x = lane.Best.ToArray();
                var rng = new Random(seed);
                for (int j = 0; j < 1 + visit / 6 % 4; j++)
                {
                    int i = rng.Next(x.Length);
                    x[i] = (x[i] + rng.Next(1, p)) % p;
                }
                if (!HasProducts(x)) x = lane.Best;
                lane.Restarts++;
            }
            var (y, errors, ms) = ModeStep(x, p, (int)((visit + visit / 6) % 3), seed, trials);
            lane.Current = y;
            lane.KernelMs += ms;
            if (errors == 0) { lane.Current = lane.Best; return (Lift(CompactHit(y), p, 48), ms, 4); }
            if (errors >= lane.Errors) return (null, ms, 0);
            double reward = Math.Log((lane.Errors + 1.0) / (errors + 1));
            lane.Best = y;
            lane.Errors = errors;
            lane.Gains++;
            lane.LastGain = lane.Visits;
            if (p == 7 && rank >= 46)
            {
                Defect.Protect(lane.Origin, y, errors);
                Defect.Seed(y, p);
            }
            return (null, ms, reward);
        }
    }
}
