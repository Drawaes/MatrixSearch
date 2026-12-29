internal static partial class RankGpu
{
    internal sealed record ProjectionParent(FullEntry Entry, int Deficit, int Modes);

    private static bool SaveProjection(List<ProjectionParent> bank, FullEntry candidate, int shape)
    {
        if (ModeSum(shape) > 16 || bank.Any(v => v.Entry.P == candidate.P && v.Entry.Key == candidate.Key))
            return false;
        int deficit = RankSpanProjection.Sum(candidate.Terms, candidate.P);
        var group = bank.Where(v => v.Entry.P == candidate.P).ToArray();
        var old = group.FirstOrDefault(v => v.Modes == shape) ??
            (group.Length >= 4 ? group.MaxBy(v => (v.Deficit, ModeSum(v.Modes), v.Entry.Errors)) : null);
        if (old != null)
        {
            if ((deficit, ModeSum(shape), candidate.Errors).CompareTo((old.Deficit, ModeSum(old.Modes), old.Entry.Errors)) >= 0)
                return false;
            bank.Remove(old);
        }
        bank.Add(new(candidate, deficit, shape));
        return true;
    }

    private static CornerStats MeasureProjection(CornerStats cs, byte[] pair, int[] loss, int p, int changed, bool gauge)
    {
        (int deficit, bool unit, bool valid) MeasureSide(int k)
        {
            var form = Array.ConvertAll(pair[(2256 * k)..(2256 * k + 2256)], x => (int)x);
            var e = FieldResidual(form, p);
            bool unit = loss[k] != 0 && SingleDefect(e, p);
            return (RankSpanProjection.Sum(form, p), unit, !unit && HasProducts(form) && FullImage(e, p));
        }
        var (d0, u0, v0) = MeasureSide(0);
        var (d1, u1, v1) = MeasureSide(1);
        bool ok = v0 && v1;
        if (gauge)
            return cs with
            {
                GaugePairs = cs.GaugePairs + 1,
                GaugeEligible = cs.GaugeEligible + (ok ? 1 : 0),
                GaugeWins = cs.GaugeWins + (ok && d1 < d0 ? 1 : 0),
                GaugeLosses = cs.GaugeLosses + (ok && d1 > d0 ? 1 : 0),
                GaugeUnits = cs.GaugeUnits + (u1 ? 1 : 0),
                GaugeControlUnits = cs.GaugeControlUnits + (u0 ? 1 : 0),
                GaugeErrors = cs.GaugeErrors + (ok ? loss[1] : 0),
                GaugeControlErrors = cs.GaugeControlErrors + (ok ? loss[0] : 0)
            };
        return cs with
        {
            SpanPairs = cs.SpanPairs + 1,
            SpanWide = cs.SpanWide + (changed >= 13 ? 1 : 0),
            SpanUnits = cs.SpanUnits + (u1 ? 1 : 0),
            SpanControlUnits = cs.SpanControlUnits + (u0 ? 1 : 0),
            SpanEligible = cs.SpanEligible + (ok ? 1 : 0),
            SpanBetter = cs.SpanBetter + (ok && d1 < d0 ? 1 : 0),
            SpanWorse = cs.SpanWorse + (ok && d1 > d0 ? 1 : 0),
            SpanEligibleErrors = cs.SpanEligibleErrors + (ok ? loss[1] : 0),
            SpanEligibleControlErrors = cs.SpanEligibleControlErrors + (ok ? loss[0] : 0),
            SpanWins = cs.SpanWins + (d1 < d0 ? 1 : 0),
            SpanLosses = cs.SpanLosses + (d1 > d0 ? 1 : 0),
            SpanErrors = cs.SpanErrors + loss[1],
            SpanControlErrors = cs.SpanControlErrors + loss[0],
            SpanHits = cs.SpanHits + (loss[1] == 0 ? 1 : 0)
        };
    }
}
