using static RankGpu;
using PrimeLane = RankGpu.LiveState.PrimeLane;

internal static partial class DefectChecks
{
    private static void CheckLowerObstruction(int[] factors)
    {
        int[] residual = FieldResidual(factors, 7);
        var witness = LiveState.GetJacobianObstructionWitness(factors, 7, residual);
        if (!witness.Obstructed)
            return;

        VerifyWitness(factors, 7, residual, witness.Witness, 1, "rank-46 deletion");
        if (LiveState.TryApplyWitnessCoupledEscape(factors, 7, null, [], new Random(4609), out int[] escaped, out _))
            Require(WitnessDot(witness.Witness, FieldResidual(escaped, 7), 7) == 0,
                "coupled two-leg escape failed to annihilate the obstruction");
    }

    private static int WitnessDot((int Cell, int Weight)[] witness, int[] residual, int p)
    {
        int dot = 0;
        foreach (var (cell, weight) in witness)
            dot = (dot + weight * Mod(residual[cell], p)) % p;
        return dot;
    }

    private static void VerifyWitness(int[] factors, int p, int[] residual, (int Cell, int Weight)[] witness,
        int expected, string context)
    {
        Require(witness.Length != 0 && WitnessDot(witness, residual, p) == expected,
            $"{context} failed w^T R == {expected}");

        // Contract against the other two legs to check all 16 Jacobian columns of each product leg.
        Span<int> row = stackalloc int[16];
        for (int start = 0; start < factors.Length; start += Width)
            for (int a = 0; a < 3; a++)
            {
                row.Clear();
                int b = (a + 1) % 3, c = (a + 2) % 3;
                foreach (var (cell, weight) in witness)
                {
                    int i = (cell >> (8 - 4 * a)) & 15;
                    int j = (cell >> (8 - 4 * b)) & 15;
                    int k = (cell >> (8 - 4 * c)) & 15;
                    row[i] += weight * Mod(factors[start + 16 * b + j], p) * Mod(factors[start + 16 * c + k], p);
                }
                foreach (int value in row)
                    if (Mod(value, p) != 0)
                        throw new InvalidDataException($"{context} failed w^T J == 0 at product {start / Width}, leg {a}");
            }
    }

    private static void CheckImportedCleanSeeds(LiveState saved)
    {
        for (int rk = 40; rk <= 46; rk++)
        {
            var cleanLane = CleanSeed(saved, rk);
            Require(cleanLane.CleanBestErrors is > 0 and < 4096 && cleanLane.CleanExploreBudget > 0,
                $"missing imported Protected Clean Archive seed at rank {rk}");
            int[] cRes = FieldResidual(cleanLane.CleanBest, cleanLane.P);
            var cSub = LiveState.Evaluate216(cleanLane.CleanBest, cleanLane.P, cleanLane.BasisInv, cRes);
            Require(IsLowerClean(cSub),
                $"imported CleanBest at rank {rk} failed four-law 0/0/0/0 verification");

            var mw = LiveState.GetMultiWitnessObstructionBasis(cleanLane.CleanBest, cleanLane.P, maxWitnesses: 12, cRes);
            Require(mw.NormalWeight > 0 && mw.Witnesses.Length > 0, $"expected obstructed multi-witness basis at rank {rk}");
            foreach (var witness in mw.Witnesses)
                VerifyWitness(cleanLane.CleanBest, cleanLane.P, cRes, witness, 1, $"rank {rk} obstruction");
            RequireIndependentWitnesses(mw.Witnesses, cleanLane.P, rk);
        }
    }

    private static void RequireIndependentWitnesses((int Cell, int Weight)[][] witnesses, int p, int rk)
    {
        // Eliminate independently of the solver, retaining only columns used by a witness.
        int[] cells = [.. witnesses.SelectMany(row => row.Select(x => x.Cell)).Distinct().Order()];
        var rows = new int[witnesses.Length][];
        for (int q = 0; q < rows.Length; q++)
        {
            rows[q] = new int[cells.Length];
            foreach (var (cell, weight) in witnesses[q])
                rows[q][Array.BinarySearch(cells, cell)] = Mod(weight, p);
        }

        int rank = 0;
        for (int col = 0; col < cells.Length && rank < rows.Length; col++)
        {
            int pivot = rank;
            while (pivot < rows.Length && rows[pivot][col] == 0)
                pivot++;
            if (pivot == rows.Length)
                continue;
            (rows[rank], rows[pivot]) = (rows[pivot], rows[rank]);
            int inverse = Reciprocal(rows[rank][col], p);
            for (int i = rank + 1; i < rows.Length; i++)
            {
                int scale = rows[i][col] * inverse % p;
                if (scale == 0)
                    continue;
                for (int j = col; j < cells.Length; j++)
                    rows[i][j] = Mod(rows[i][j] - scale * rows[rank][j], p);
            }
            rank++;
        }
        Require(rank == rows.Length, $"witnesses at rank {rk} were linearly dependent ({rank} < {rows.Length})");
    }

    private static void CheckHomogeneousGuards(PrimeLane r46Clean)
    {
        int p46 = r46Clean.P;
        int[] res46 = FieldResidual(r46Clean.CleanBest, p46);
        var mw46 = LiveState.GetMultiWitnessObstructionBasis(r46Clean.CleanBest, p46, maxWitnesses: 16, res46);
        Require(mw46.HomogeneousGuards is { Length: > 0 }, "expected homogeneous cokernel guards K_0 on R46 clean seed");
        foreach (var guard in mw46.HomogeneousGuards!)
            VerifyWitness(r46Clean.CleanBest, p46, res46, guard, 0, "rank-46 homogeneous guard");

        bool quietOk = LiveState.TryMultiProductNonlinearRepair(r46Clean.CleanBest, p46, r46Clean.BasisInv, [],
            new Random(20261229), out int[] quietOut, out _, out _, out _, out _, out int quietCleared,
            out _, out _, out _, out var quietMetrics, strictSingleLegHelpers: true);
        Require(quietOk && quietCleared > 0 && quietMetrics.HomogeneousQuiet > 0,
            $"expected positive HomogeneousQuiet on <=96-error R46 clean seed (cleared={quietCleared}, quiet={quietMetrics.HomogeneousQuiet})");
        int[] quietRes = FieldResidual(quietOut, p46);
        Require(quietMetrics.HomogeneousQuiet == LiveState.CountAnnihilatedWitnesses(mw46.HomogeneousGuards!, quietRes, p46),
            "HomogeneousQuiet count mismatch with post-repair residual");
    }
}
