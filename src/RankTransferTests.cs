internal static partial class RankGpu
{
    private static void TestTransfers(int[] control, int d)
    {
        var rng = new Random(2719);
        foreach (int count in new[] { 2, 3, 4, 8, 14 })
        {
            var r = new double[4096];
            for (int j = 0; j < count; j++)
                r[j * 273] = j % 2 == 0 ? 1 : -1;
            var fit = FitResidual((double[])r.Clone(), count, count);
            if (fit.Products.Length != count * Width || fit.Share < .999999 ||
                Math.Abs(fit.Single - 1.0 / count) > 1e-9)
                throw new InvalidOperationException("Incorrect joint missing-product fit");
            for (int t = 0; t < fit.Products.Length; t += Width)
                AccumulateTerm(r, fit.Products.AsSpan(t, Width), -1);
            if (Inner(r, r) > 1e-12)
                throw new InvalidOperationException("Residual reconstruction mismatch");
        }
        Progress lower = new(), upper = new();
        var dropped = DropProducts(control, d, 44, rng, false);
        RememberRepair(lower, dropped, d, GridResidual(dropped, d), 1);
        var wide = LiftGrid(lower, upper, out int den, 3) ?? throw new InvalidOperationException("No three-step lift");
        if (wide.Length != 47 * Width || den != d || !HasProducts(wide))
            throw new InvalidOperationException("Invalid three-step lift");
        var p = RememberRepair(upper, wide, d, GridResidual(wide, d), 2);
        var narrow = CompressGrid(p, 3, rng, true);
        if (narrow.Length != dropped.Length || !HasProducts(narrow) || !narrow.AsSpan()[^(3 * Width)..].SequenceEqual(wide.AsSpan()[^(3 * Width)..]))
            throw new InvalidOperationException("Transfer reversed its appended terms");
        var snap = upper.Snapshot();
        RewardTransfer(upper, 2, false, 0, double.MaxValue);
        if (snap.Transfers[2].Winner != null || upper.Transfers[2].Remaining != 3)
            throw new InvalidOperationException("Transfer reward was not isolated");
        var x = Array.ConvertAll(wide, v => (double)v / d);
        Candidate seed = Link(new(47, 2, 0, 0, 0, "rebuild", Loss(x), x), null, "local-1");
        var member = new LocalMember(seed, 1, 1, [0, 1]);
        ProtectFit(upper, member);
        ProtectFit(upper, member);
        if (upper.Protected.Length != 1 || snap.Protected.Length != 0)
            throw new InvalidOperationException("Protected duplicate");
        double ms = 0;
        for (int i = 0; i < 3; i++)
            GrowProtected(upper, rng, i + 3, ref ms);
        if (upper.Protected.Length != 0 || upper.ProtectedVisits != 3)
            throw new InvalidOperationException("Early retirement");
        ValidateGrids(upper, 47);
        ValidateGroups(upper, 47);
        // The same shared direction occurs in two permuted numerical leaders.
        double[] units = UnitTerms(x)!;
        Array.Copy(units, 0, units, Width, Width);
        for (int i = Width + 32; i < 2 * Width; i++)
            units[i] *= -1;
        double[] peer = [.. units[Width..], .. units[..Width]];
        bool found = false;
        for (int i = 0; i < 32; i++)
            if (FindRelation(units, [peer], rng) is { Cancels: true, Support: 2 })
            {
                found = true;
                break;
            }
        if (!found)
            throw new InvalidOperationException("No repeated cancellation detected");
        GuidedReconstruction(upper, [seed], 6, rng, ref ms);
        if (upper.GuidedLegChecks != 1)
            throw new InvalidOperationException("Missing exact leg reconstruction");
        ValidateGrids(upper, 47);
        var test = new Progress();
        var a = new RepairPoint(1, wide, new(2, 7, 7), 1, 1);
        var b = new RepairPoint(1, dropped, new(0, 18, 18), 2, 2);
        OfferObjectives(test, b);
        OfferObjectives(test, a);
        if (test.Fewest[0] != a || test.LeastLoss[0] != a || test.Simplest[0] != b || a.Energy < b.Energy)
            throw new InvalidOperationException("Score populations collapsed");
        Console.WriteLine("Joint residual fits, three-rank transfers, protected generations, independent objectives and guided reconstruction passed.");
    }
}
