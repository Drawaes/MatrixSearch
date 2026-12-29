internal static partial class RankGpu
{
    private sealed partial class FullRepairRound
    {
        private void ScoreBatch(Batch batch)
        {
            if (corner)
                ScoreCorners(batch);
            else
                batch.Scores = FullScores(batch.Target, batch.Starts, prime, 4, (uint)rng.Next(), batch.Locks, batch.Weights);

            int wins = 0, losses = 0;
            for (int j = 0; j < batch.Count; j += 2)
            {
                if (batch.Scores[j + 1] < batch.Scores[j])
                    wins++;
                if (batch.Scores[j + 1] > batch.Scores[j])
                    losses++;
            }
            cell = cell with { Pairs = cell.Pairs + batch.Count / 2, Wins = cell.Wins + wins, Losses = cell.Losses + losses };
            if (corner)
                TryAppendProjectionPair(batch);
        }

        private void ScoreCorners(Batch batch)
        {
            batch.Invalid = new int[batch.Count];
            bool paired = batch.Watched || batch.FillMissing;
            CornerScores(batch.Target, batch.Starts, prime, 4, (uint)rng.Next(), batch.Locks, batch.Weights,
                128, batch.Invalid, paired);
            // The watched treatment performs another sweep, invalidating the ranks.
            if (!batch.Watched && (cornerStats.ModeBatches < 256 ||
                32 * cornerStats.ModeNew >= cornerStats.ModeBatches || cell.Visits / 12 % 4 == 0))
                batch.Modes = new int[batch.Count];
            batch.Scores = RankedCorners(batch.Target, batch.Starts, prime, 4, (uint)rng.Next(), batch.Locks, batch.Weights,
                cornerStats.LastBonus, batch.Invalid, paired, batch.Modes);
            if (batch.FillMissing)
                RecordCoverage(batch);
            if (batch.Watched)
            {
                batch.Scores = WatchedScores(batch.Seed, batch.Target, batch.Starts, (uint)rng.Next(), -4, batch.Invalid, out int[] costs);
                cornerStats = cornerStats with
                {
                    WatchPairs = cornerStats.WatchPairs + batch.Count / 2,
                    WatchTrial = cornerStats.WatchTrial + Enumerable.Range(0, batch.Count / 2).Sum(j => costs[2 * j + 1]),
                    WatchControl = cornerStats.WatchControl + Enumerable.Range(0, batch.Count / 2).Sum(j => costs[2 * j]),
                    WatchTrialErrors = cornerStats.WatchTrialErrors + Enumerable.Range(0, batch.Count / 2).Sum(j => batch.Scores[2 * j + 1]),
                    WatchControlErrors = cornerStats.WatchControlErrors + Enumerable.Range(0, batch.Count / 2).Sum(j => batch.Scores[2 * j])
                };
            }
            long better = 0, worse = 0, together = 0, trialIntact = 0, controlIntact = 0;
            for (int j = 0; j < batch.Count; j += 2)
            {
                if (batch.Invalid[j + 1] < batch.Invalid[j])
                {
                    better++;
                    if (batch.Scores[j + 1] <= batch.Scores[j])
                        together++;
                }
                if (batch.Invalid[j + 1] > batch.Invalid[j])
                    worse++;
                if (batch.Invalid[j + 1] == 0)
                    trialIntact++;
                if (batch.Invalid[j] == 0)
                    controlIntact++;
            }
            if (batch.Watched)
                CompareWatchedFinalists(batch, trialIntact, controlIntact);
            cornerStats = cornerStats with
            {
                Pairs = cornerStats.Pairs + batch.Count / 2,
                Wins = cornerStats.Wins + better,
                Losses = cornerStats.Losses + worse,
                JointGains = cornerStats.JointGains + together,
                TrialIntact = cornerStats.TrialIntact + trialIntact,
                ControlIntact = cornerStats.ControlIntact + controlIntact
            };
        }

        private void RecordCoverage(Batch batch)
        {
            if (!batch.Starts.AsSpan(0, 2256).SequenceEqual(batch.Starts.AsSpan(2256, 2256)))
                throw new InvalidDataException("Unequal coverage controls");
            int Count(int side, int threshold) => Enumerable.Range(1, batch.Count / 2 - 1)
                .Count(k => batch.Invalid[2 * k + side] == 0 && batch.Scores[2 * k + side] <= threshold);
            cell = cell with
            {
                CoverPairs = cell.CoverPairs + batch.Count / 2 - 1,
                CoverGood = cell.CoverGood + Count(1, 64),
                CoverBase = cell.CoverBase + Count(0, 64),
                CoverLow = cell.CoverLow + Count(1, 16),
                CoverLowBase = cell.CoverLowBase + Count(0, 16),
                CoverHits = cell.CoverHits + batch.Scores.Count(v => v == 0)
            };
        }

        private void CompareWatchedFinalists(Batch batch, long trialIntact, long controlIntact)
        {
            long lower = 0, higher = 0;
            for (int j = 0; j < batch.Count; j += 2)
            {
                if (batch.Scores[j + 1] < batch.Scores[j])
                    lower++;
                if (batch.Scores[j + 1] > batch.Scores[j])
                    higher++;
            }
            // Compare one best intact nonzero finalist per side.
            int[] penalty = new int[2];
            DirectionAudit? Finalist(int side)
            {
                foreach (int i in Enumerable.Range(0, batch.Count / 2).Select(t => 2 * t + side)
                    .Where(i => batch.Invalid[i] == 0).OrderBy(i => batch.Scores[i]).Take(6))
                {
                    var f = Array.ConvertAll(batch.Starts[(i * 2256)..(i * 2256 + 2256)], v => (int)v);
                    var e = FieldResidual(f, prime);
                    if (HasProducts(f) && !SingleDefect(e, prime) && FullImage(e, prime))
                    {
                        penalty[side] = RankPenalty(f, witnesses);
                        return AuditSupports(f);
                    }
                }
                return null;
            }
            var c0 = Finalist(0);
            var c1 = Finalist(1);
            bool pair = c0 != null && c1 != null;
            if (pair)
                cornerStats = cornerStats with
                {
                    WatchFinals = cornerStats.WatchFinals + 1,
                    WatchWins = cornerStats.WatchWins + (c1!.Violations < c0!.Violations ? 1 : 0),
                    WatchLosses = cornerStats.WatchLosses + (c1.Violations > c0.Violations ? 1 : 0),
                    WatchTrialRank = cornerStats.WatchTrialRank + penalty[1],
                    WatchControlRank = cornerStats.WatchControlRank + penalty[0]
                };
            cornerStats = cornerStats with
            {
                Matched = cornerStats.Matched + batch.Count / 2,
                Lower = cornerStats.Lower + lower,
                Higher = cornerStats.Higher + higher,
                TrialPass = cornerStats.TrialPass + trialIntact,
                ControlPass = cornerStats.ControlPass + controlIntact,
                TrialErrors = cornerStats.TrialErrors + Enumerable.Range(0, batch.Count / 2).Sum(t => batch.Scores[2 * t + 1]),
                ControlErrors = cornerStats.ControlErrors + Enumerable.Range(0, batch.Count / 2).Sum(t => batch.Scores[2 * t]),
                DirectionPairs = cornerStats.DirectionPairs + (pair ? 1 : 0),
                RankWins = cornerStats.RankWins + (pair && penalty[1] < penalty[0] ? 1 : 0),
                RankLosses = cornerStats.RankLosses + (pair && penalty[1] > penalty[0] ? 1 : 0),
                Penalty = cornerStats.Penalty + (pair ? penalty[1] : 0),
                ControlPenalty = cornerStats.ControlPenalty + (pair ? penalty[0] : 0),
                DirectionWins = cornerStats.DirectionWins + (pair && c1!.Violations < c0!.Violations ? 1 : 0),
                DirectionLosses = cornerStats.DirectionLosses + (pair && c1!.Violations > c0!.Violations ? 1 : 0)
            };
        }

        // A separate matched pair keeps the ordinary corner treatment unchanged.
        private void TryAppendProjectionPair(Batch batch)
        {
            bool gauge = prime == 5 && phase is 3 or 5 &&
                (cornerStats.GaugeAttempts < 256 || cell.Visits / 12 % 8 == 0 ||
                 cornerStats.GaugeWins > cornerStats.GaugeLosses && cornerStats.GaugeErrors <= cornerStats.GaugeControlErrors);
            if (gauge || phase is 1 or 2 &&
               (cornerStats.SpanEligible < 128 || cell.Visits / 12 % 8 == 0 ||
                cornerStats.SpanBetter > cornerStats.SpanWorse && cornerStats.SpanEligibleErrors <= 1.15 * cornerStats.SpanEligibleControlErrors))
            {
                double before = timer.Elapsed.TotalMilliseconds;
                int changed;
                var projected = gauge ? RankGauge47.Reduce(batch.Seed, prime, rng, 12, true, out changed) :
                    RankSpanProjection.Improve(batch.Seed, prime, rng, out changed);
                if (changed == 0)
                    projected = null;
                if (projected != null)
                {
                    byte[] pair = [.. batch.Source, .. Array.ConvertAll(projected, v => (byte)v)];
                    int[] invalid = new int[2], loss = new int[2];
                    if (RankSpanProjection.Wrong(projected, prime) == 0)
                    {
                        invalid[0] = SingularCorners(batch.Error, prime);
                        loss[0] = batch.Wrong.Length;
                    }
                    else
                    {
                        CornerScores(batch.Target, pair, prime, 4, (uint)rng.Next(), batch.Locks, batch.Weights, 128, invalid, true);
                        loss = CornerScores(batch.Target, pair, prime, 4, (uint)rng.Next(), batch.Locks, batch.Weights,
                            cornerStats.LastBonus, invalid, true);
                    }
                    cornerStats = MeasureProjection(cornerStats, pair, loss, prime, changed, gauge);
                    batch.Starts = [.. batch.Starts, .. pair];
                    batch.Scores = [.. batch.Scores, .. loss];
                    batch.Invalid = [.. batch.Invalid, .. invalid];
                    cell = cell with { Pairs = cell.Pairs + 1 };
                }
                double elapsed = timer.Elapsed.TotalMilliseconds - before;
                cornerStats = gauge
                    ? cornerStats with { GaugeAttempts = cornerStats.GaugeAttempts + 1, GaugeMs = cornerStats.GaugeMs + elapsed }
                    : cornerStats with { SpanAttempts = cornerStats.SpanAttempts + 1, SpanMs = cornerStats.SpanMs + elapsed };
            }
        }
    }
}
