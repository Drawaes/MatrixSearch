internal static partial class RankGpu
{
    internal sealed partial class LiveModularOrbit
    {
        internal sealed record CoupledHit(int[] Z, int LoopErrors, int[] Expanded, int TensorErrors);

        internal sealed partial class LoopPlan
        {
            // A row depends on layers 1,4,5 of its own orbit. A column
            // depends on 0,2,3. For any one layer on each side, sixteen
            // basis probes recover all 4096 bilinear forms exactly.
            internal CoupledHit? Coupled(int[] z, int pair, LiveSatClient client, int seed, int budget)
            {
                int[] rows = [1, 4, 5], cols = [0, 2, 3];
                int row = 4 * rows[pair / 3], col = 4 * cols[pair % 3];
                byte[] frame = new byte[128 + 16 * 4096];
                for (int i = 0; i < 64; i++)
                {
                    frame[i] = checked((byte)owner[i]);
                    frame[64 + i] = checked((byte)first[i]);
                }
                int[] y = z.ToArray(), initial = new int[8 * ids.Length];
                for (int b = 0; b < ids.Length; b++)
                {
                    Array.Copy(z, b * 24 + row, initial, b * 8, 4);
                    Array.Copy(z, b * 24 + col, initial, b * 8 + 4, 4);
                }
                var matrix = new int[4096];
                for (int k = 0; k < 16; k++)
                {
                    for (int b = 0; b < ids.Length; b++)
                        for (int j = 0; j < 4; j++)
                        {
                            y[b * 24 + row + j] = j == k / 4 ? 1 : 0;
                            y[b * 24 + col + j] = j == k % 4 ? 1 : 0;
                        }
                    FillMatrix(y, matrix);
                    for (int h = 0; h < 4096; h++)
                        frame[128 + 16 * h + k] = (byte)matrix[h];
                }
                // Check the exact model before sending it. An incorrect
                // coefficient table could otherwise look like infeasibility.
                FillMatrix(z, matrix);
                int before = 0;
                for (int h = 0; h < 4096; h++)
                {
                    int sum = 0, a = 8 * owner[h / 64], b = 8 * owner[h % 64] + 4;
                    for (int k = 0; k < 16; k++)
                        sum += frame[128 + 16 * h + k] * initial[a + k / 4] * initial[b + k % 4];
                    if (sum % p != matrix[h])
                        throw new InvalidDataException("Incorrect bilinear loop equation");
                    if (matrix[h] != Target(h))
                        before++;
                }
                var result = client.Repair(initial, p, seed, budget, frame);
                if (result.AsSpan().SequenceEqual(initial))
                    return null;
                for (int b = 0; b < ids.Length; b++)
                {
                    Array.Copy(result, b * 8, y, b * 24 + row, 4);
                    Array.Copy(result, b * 8 + 4, y, b * 24 + col, 4);
                }
                FillMatrix(y, matrix);
                CheckDiagonal(matrix);
                int after = CountErrors(matrix);
                if (after >= before)
                    throw new IOException("LiveSat loop solution did not reduce loop errors");
                var expanded = Expand(y);
                int tensor = CountFieldErrors(expanded, p);
                if ((after == 0) != (tensor == 0) || !HasProducts(expanded))
                    throw new IOException("LiveSat loop solution failed full replay");
                return new(y, after, expanded, tensor);
            }
        }
    }

    internal sealed partial class LiveState
    {
        public Dictionary<string, int> LoopSatAttempts { get; set; } = [];

        internal static string LoopCandidateKey(string name, int rank, int p, ReadOnlySpan<int> sectors, ReadOnlySpan<int> z)
        {
            ulong hash = 14695981039346656037UL;
            foreach (int s in sectors)
                hash = unchecked((hash ^ (uint)s) * 1099511628211UL);
            hash = unchecked((hash ^ 0xFFUL) * 1099511628211UL);
            foreach (int v in z)
                hash = unchecked((hash ^ (uint)v) * 1099511628211UL);
            return $"{name}/R{rank}/F{p}/{hash:X16}";
        }

        private bool StartLoopRepair(int index, int seed)
        {
            var targets = new List<(int LoopIndex, LiveModularOrbit.LoopLane Lane, int[] Z, int[] Sectors, int[] Factors, int LoopErr, int TensorErr, string Key, int Pair)>();
            for (int i = 0; i < Loops.Count; i++)
            {
                var lane = Loops[i];
                if (lane.Errors is > 0 and <= 160 && lane.BestZ.Length > 0)
                {
                    string key = LoopCandidateKey(lane.Name, lane.Rank, lane.P, lane.BestSectors, lane.BestZ);
                    int pair = LoopSatAttempts.GetValueOrDefault(key);
                    if (pair < 9)
                        targets.Add((i, lane, lane.BestZ, lane.BestSectors, lane.Best, lane.Errors, lane.TensorErrors, key, pair));
                }
                int[] tZ = lane.FeasibleTensorBestZ.Length > 0 ? lane.FeasibleTensorBestZ : lane.TensorBestZ;
                int[] tSec = lane.FeasibleTensorBestZ.Length > 0 ? lane.FeasibleTensorBestSectors : lane.TensorBestSectors;
                int[] tFac = lane.FeasibleTensorBestZ.Length > 0 ? lane.FeasibleTensorBest : lane.TensorBest;
                int tLoop = lane.FeasibleTensorBestZ.Length > 0 ? lane.FeasibleTensorBestLoop : lane.TensorBestLoop;
                int tErr = lane.FeasibleTensorBestZ.Length > 0 ? lane.FeasibleMinTensor : lane.MinTensor;
                if (tErr is > 0 and <= 320 && tLoop is > 0 and <= 256 &&
                    tZ.Length > 0 && !tZ.AsSpan().SequenceEqual(lane.BestZ))
                {
                    string key = LoopCandidateKey(lane.Name, lane.Rank, lane.P, tSec, tZ);
                    int pair = LoopSatAttempts.GetValueOrDefault(key);
                    if (pair < 9)
                        targets.Add((i, lane, tZ, tSec, tFac, tLoop, tErr, key, pair));
                }
            }
            var chosen = targets.OrderBy(t => t.Pair).ThenBy(t => Math.Min(t.LoopErr, t.TensorErr)).FirstOrDefault();
            if (chosen.Lane == null)
                return false;
            if (!LoopSatAttempts.ContainsKey(chosen.Key) && LoopSatAttempts.Count >= 2048)
                LoopSatAttempts.Remove(LoopSatAttempts.Keys.First());
            LoopSatAttempts[chosen.Key] = chosen.Pair + 1;
            RepairRequests++;
            int p = chosen.Lane.P, origLoop = chosen.LoopErr, origTensor = chosen.TensorErr, loopIndex = chosen.LoopIndex, pairIdx = chosen.Pair;
            string name = chosen.Lane.Name;
            int[] bestZ = chosen.Z, bestSectors = chosen.Sectors, bestFactors = chosen.Factors;
            var solver = solvers[index];
            sat[index] = Task.Run(() =>
            {
                var plan = new LiveModularOrbit.LoopPlan(name, p, bestSectors);
                var hit = plan.Coupled(bestZ, pairIdx, solver, seed, 3000);
                return new SatResult(index, p, hit?.Expanded ?? bestFactors, origLoop,
                    hit?.LoopErrors ?? origLoop, hit != null, [], -1,
                    LoopIndex: loopIndex, LoopZ: hit?.Z, LoopSectors: bestSectors,
                    LoopTensorErrors: hit?.TensorErrors ?? origTensor);
            });
            return true;
        }
    }
}
