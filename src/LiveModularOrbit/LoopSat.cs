internal static unsafe partial class RankGpu
{
    private sealed partial class LiveModularOrbit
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
                for (int k = 0; k < 16; k++)
                {
                    for (int b = 0; b < ids.Length; b++)
                        for (int j = 0; j < 4; j++)
                        {
                            y[b * 24 + row + j] = j == k / 4 ? 1 : 0;
                            y[b * 24 + col + j] = j == k % 4 ? 1 : 0;
                        }
                    var m = Matrix(y);
                    for (int h = 0; h < 4096; h++) frame[128 + 16 * h + k] = (byte)m[h];
                }
                // Check the exact model before sending it. An incorrect
                // coefficient table could otherwise look like infeasibility.
                var current = Matrix(z);
                int before = 0;
                for (int h = 0; h < 4096; h++)
                {
                    int sum = 0, a = 8 * owner[h / 64], b = 8 * owner[h % 64] + 4;
                    for (int k = 0; k < 16; k++)
                        sum += frame[128 + 16 * h + k] * initial[a + k / 4] * initial[b + k % 4];
                    if (sum % p != current[h]) throw new InvalidDataException("Incorrect bilinear loop equation");
                    if (current[h] != Target(h)) before++;
                }
                var result = client.Repair(initial, p, seed, budget, frame);
                if (result.AsSpan().SequenceEqual(initial)) return null;
                for (int b = 0; b < ids.Length; b++)
                {
                    Array.Copy(result, b * 8, y, b * 24 + row, 4);
                    Array.Copy(result, b * 8 + 4, y, b * 24 + col, 4);
                }
                var afterMat = Matrix(y);
                CheckDiagonal(afterMat);
                int after = afterMat.Where((v, i) => v != Target(i)).Count();
                if (after >= before)
                    throw new IOException("LiveSat loop solution did not reduce loop errors");
                var expanded = Expand(y);
                int tensor = FieldResidual(expanded, p).Count(x => x != 0);
                if ((after == 0) != (tensor == 0) || !HasProducts(expanded))
                    throw new IOException("LiveSat loop solution failed full replay");
                return new(y, after, expanded, tensor);
            }
        }
    }

    private sealed partial class LiveState
    {
        public Dictionary<string, int> LoopSatAttempts { get; set; } = [];

        private bool StartLoopRepair(int index, int seed)
        {
            foreach (var lane in Loops.Where(l => l.Errors is > 0 and <= 160 && l.BestZ.Length > 0)
                .OrderBy(l => l.Errors))
            {
                string key = $"{lane.Name}/R{lane.Rank}/F{lane.P}/{lane.Errors}";
                int pair = LoopSatAttempts.GetValueOrDefault(key);
                if (pair >= 9) continue;
                int loopIndex = Loops.IndexOf(lane);
                int p = lane.P, origLoop = lane.Errors, origTensor = lane.TensorErrors;
                string name = lane.Name;
                int[] bestZ = lane.BestZ, bestSectors = lane.BestSectors, bestFactors = lane.Best;
                var solver = solvers[index];
                LoopSatAttempts[key] = pair + 1;
                RepairRequests++;
                sat[index] = Task.Run(() =>
                {
                    var plan = new LiveModularOrbit.LoopPlan(name, p, bestSectors);
                    var hit = plan.Coupled(bestZ, pair, solver, seed, 3000);
                    return new SatResult(index, p, hit?.Expanded ?? bestFactors, origLoop,
                        hit?.LoopErrors ?? origLoop, hit != null, [], -1,
                        LoopIndex: loopIndex, LoopZ: hit?.Z, LoopSectors: bestSectors,
                        LoopTensorErrors: hit?.TensorErrors ?? origTensor);
                });
                return true;
            }
            return false;
        }
    }
}
