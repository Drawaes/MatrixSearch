internal static unsafe partial class RankGpu
{
    private sealed partial class LiveModularOrbit
    {
        internal sealed partial class LoopPlan
        {
            // A row depends on layers 1,4,5 of its own orbit. A column
            // depends on 0,2,3. For any one layer on each side, sixteen
            // basis probes recover all 4096 bilinear forms exactly.
            internal int[]? Coupled(int[] z, int pair, LiveSatClient client, int seed, int budget)
            {
                int[] rows = [1, 4, 5], cols = [0, 2, 3];
                int row = 4 * rows[pair / 3], col = 4 * cols[pair % 3];
                byte[] frame = new byte[64 + 16 * 4096];
                for (int i = 0; i < 64; i++) frame[i] = checked((byte)owner[i]);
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
                    for (int h = 0; h < 4096; h++) frame[64 + 16 * h + k] = (byte)m[h];
                }
                // Check the exact model before sending it. An incorrect
                // coefficient table could otherwise look like infeasibility.
                var current = Matrix(z);
                for (int h = 0; h < 4096; h++)
                {
                    int sum = 0, a = 8 * owner[h / 64], b = 8 * owner[h % 64] + 4;
                    for (int k = 0; k < 16; k++)
                        sum += frame[64 + 16 * h + k] * initial[a + k / 4] * initial[b + k % 4];
                    if (sum % p != current[h]) throw new InvalidDataException("Incorrect bilinear loop equation");
                }
                var result = client.Repair(initial, p, seed, budget, frame);
                if (result.AsSpan().SequenceEqual(initial)) return null;
                for (int b = 0; b < ids.Length; b++)
                {
                    Array.Copy(result, b * 8, y, b * 24 + row, 4);
                    Array.Copy(result, b * 8 + 4, y, b * 24 + col, 4);
                }
                var expanded = Expand(y);
                if (Errors(y) != 0 || FieldResidual(expanded, p).Any(x => x != 0))
                    throw new IOException("LiveSat loop solution failed full replay");
                return expanded;
            }
        }
    }

    private sealed partial class LiveState
    {
        public Dictionary<string, int> LoopSatAttempts { get; set; } = [];

        private bool StartLoopRepair(int index, int seed)
        {
            foreach (var lane in Loops.Where(l => l.Errors is > 0 and <= 24 && l.BestZ.Length > 0)
                .OrderBy(l => l.Errors))
            {
                string key = $"{lane.Name}/R{lane.Rank}/F{lane.P}/{lane.Errors}";
                int pair = LoopSatAttempts.GetValueOrDefault(key);
                if (pair >= 9) continue;
                var solver = solvers[index];
                LoopSatAttempts[key] = pair + 1;
                RepairRequests++;
                sat[index] = Task.Run(() =>
                {
                    var plan = new LiveModularOrbit.LoopPlan(lane.Name, lane.P, lane.BestSectors);
                    var hit = plan.Coupled(lane.BestZ, pair, solver, seed, 3000);
                    return new SatResult(index, lane.P, hit ?? lane.Best, lane.TensorErrors,
                        hit == null ? lane.TensorErrors : 0, hit != null, [], -1);
                });
                return true;
            }
            return false;
        }
    }
}
