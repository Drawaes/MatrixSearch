using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveDefect
    {
        private static void CheckHomogeneousFeedback()
        {
            // A single pivot e0 + 4e1 + 2e3, with parent remainder 2e1 + 3e2 over F7.
            var rows = new ushort[]?[4096];
            rows[0] = [1, 20, 50];
            byte[] parent = new byte[4096];
            parent[1] = 2;
            parent[2] = 3;
            var quotient = new LiveState.HomogeneousQuotient(7, rows, parent);
            int[] residual = new int[4096];
            residual[0] = 1;
            residual[1] = 4;
            residual[3] = 2;
            Require(quotient.Check(residual).LinearCompatible, "pivot image did not reduce to zero");
            residual[1] += 6;
            residual[2] = 9;
            var scaled = quotient.Check(residual);
            Require(scaled.Quiet && !scaled.LinearCompatible, "nonzero proportional remainder misclassified");
            residual[2]++;
            var ratio = quotient.Check(residual);
            Require(ratio.RatioMismatch == 1 && ratio.NewSpill == 0 && !ratio.Quiet,
                "old-support mismatch passed full guard");
            residual[3]++;
            List<(int Cell, int Weight)[]> cuts = [];
            var both = quotient.Check(residual, cuts);
            Require(both.NewSpill == 1 && both.RatioMismatch == 1 && cuts.Count == 2,
                "guard generation omitted a violation class");
            foreach (var cut in cuts)
            {
                int[] w = new int[4096];
                foreach (var (i, value) in cut) w[i] = value;
                Require((w[0] + 4 * w[1] + 2 * w[3]) % 7 == 0 && (2 * w[1] + 3 * w[2]) % 7 == 0 &&
                    cut.Sum(a => a.Weight * residual[a.Cell]) % 7 != 0, "lifted cut did not separate the residual");
            }
            parent[1] = parent[2] = 0;
            var zero = new LiveState.HomogeneousQuotient(7, rows, parent);
            Require(zero.Check(residual).NewSpill == 3 && zero.Check(new int[4096]).LinearCompatible,
                "zero-parent quotient requires a zero remainder");

            using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/field/clean_lower40_45.json"));
            var seed = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
                .First(l => l.GetProperty("Rank").GetInt32() == 40 && l.GetProperty("P").GetInt32() == 11);
            int[] x = seed.GetProperty("FeasibleBest").Deserialize<int[]>()!;
            int[] initial = FieldResidual(x, 11);
            Require(initial.Count(v => v != 0) > 96, "high-error guard fixture lost coverage");
            var mw = LiveState.GetMultiWitnessObstructionBasis(x, 11, 20, initial);
            var reduction = LiveState.ParentReduction(mw, x, initial);
            bool ok = LiveState.TryMultiProductNonlinearRepair(x, 11, [], [], new Random(413),
                out int[] y, out _, out _, out _, out _, out _, out _, out _, out _, out var coverage,
                strictSingleLegHelpers: true, allowPartialCover: true);
            int[] final = FieldResidual(y, 11);
            Require(ok && coverage.HomogeneousQuiet > 0 && coverage.AdaptiveTried &&
                coverage.FullCheck == reduction.Check(final) &&
                coverage.HomogeneousQuiet == LiveState.CountAnnihilatedWitnesses(mw.HomogeneousGuards!, final, 11),
                "rank-40 feedback or post-helper replay failed");
        }
    }
}
