using System.Security.Cryptography;

internal static partial class RankGpu
{
    // Replay exact hits first, then the lowest six scores per side, then intact
    // corners. Append both projection lanes, even if they missed all three cuts.
    internal static int[] FullRepairShortlist(int[] scores, int[] invalid, int originalCount)
    {
        int n = scores.Length;
        var sides = Enumerable.Range(0, 2);
        IEnumerable<int> Lanes(int side) => Enumerable.Range(0, n / 2).Select(i => 2 * i + side);
        var shortlist = Enumerable.Range(0, n).Where(i => scores[i] == 0)
            .Concat(sides.SelectMany(side => Lanes(side).OrderBy(i => scores[i]).Take(6)));
        if (invalid.Length != 0)
            shortlist = shortlist.Concat(sides.SelectMany(side => Lanes(side)
                .Where(i => invalid[i] == 0).OrderBy(i => scores[i]).Take(6)));
        return shortlist.Concat(Enumerable.Range(originalCount, n - originalCount)).Distinct().ToArray();
    }

    private sealed partial class FullRepairRound
    {
        private void SelectModeFinalists(Batch batch, List<int> extra)
        {
            if (batch.Modes is not { } modes)
                return;
            cornerStats = cornerStats with
            {
                ModeBatches = cornerStats.ModeBatches + 1,
                ModeCount = cornerStats.ModeCount + batch.OriginalCount,
                ModeUnits = cornerStats.ModeUnits + modes.Count(m => ModeSum(m) == 3)
            };
            for (int side = 0; side < 2; side++)
            {
                var ids = Enumerable.Range(0, batch.OriginalCount / 2).Select(j => 2 * j + side).OrderBy(i => batch.Scores[i]).ToArray();
                extra.AddRange(ids.Where(i => ModeSum(modes[i]) == 3).TakeLast(1));
                var nonunit = ids.Where(i => ModeSum(modes[i]) > 3).ToArray();
                if (nonunit.Length == 0)
                    continue;
                var best = nonunit.OrderBy(i => ModeSum(modes[i])).Take(3).ToArray();
                cornerStats = cornerStats with
                {
                    ModeGain = cornerStats.ModeGain + ModeSum(modes[nonunit[0]]) - ModeSum(modes[best[0]]),
                    ModeCost = cornerStats.ModeCost + batch.Scores[best[0]] - batch.Scores[nonunit[0]]
                };
                extra.AddRange(best);
            }
        }

        private int SelectSparseFinalist(Batch batch, List<int> extra)
        {
            if (batch.SparseCount == 0)
                return -1;
            int sparsePick = -1, clearPick = -1;
            double mark = timer.Elapsed.TotalMilliseconds;
            var spans = CrossSpans(batch.Source, prime);
            foreach (int i in Enumerable.Range(8, batch.OriginalCount - 8).Where(i => i % 8 < 2 && batch.Scores[i] <= batch.Wrong.Length + 8)
                .OrderBy(i => batch.Scores[i]).Take(8))
            {
                cell = cell with { SparseChecks = cell.SparseChecks + 1, GridChecks = cell.GridChecks + (batch.UseGrid ? 1 : 0) };
                var state = batch.Starts.AsSpan(i * 2256, 2256);
                if (!RankSecondLeg.ChangedTwice(batch.Source, state, prime) || !TwoDirections(spans, batch.Source, state, prime) ||
                    !RankSparseBatch.Far(batch.Source, state, prime))
                    continue;
                cell = cell with
                {
                    SparseFar = cell.SparseFar + 1,
                    SparseBest = Math.Min(cell.SparseBest, batch.Scores[i]),
                    SparseClose = cell.SparseClose + (batch.Scores[i] <= batch.Wrong.Length + 4 ? 1 : 0),
                    SparseTies = cell.SparseTies + (batch.Scores[i] <= batch.Wrong.Length ? 1 : 0)
                };
                if (batch.UseGrid)
                    cell = cell with
                    {
                        GridFar = cell.GridFar + 1,
                        GridBest = Math.Min(cell.GridBest, batch.Scores[i]),
                        GridClose = cell.GridClose + (batch.Scores[i] <= batch.Wrong.Length + 4 ? 1 : 0),
                        GridTies = cell.GridTies + (batch.Scores[i] <= batch.Wrong.Length ? 1 : 0)
                    };
                bool clear = EntrySupport(state);
                cell = cell with
                {
                    SparseRowTests = cell.SparseRowTests + 1,
                    SparseRowPass = cell.SparseRowPass + (clear ? 1 : 0),
                    GridRowPass = cell.GridRowPass + (clear && batch.UseGrid ? 1 : 0),
                    SparseRowTies = cell.SparseRowTies + (clear && batch.Scores[i] <= batch.Wrong.Length ? 1 : 0)
                };
                if (clear && clearPick < 0)
                    clearPick = i;
                if (sparsePick < 0)
                {
                    extra.Add(i);
                    sparsePick = i;
                }
            }
            if (clearPick >= 0 && clearPick != sparsePick)
            {
                extra.Add(clearPick);
                if (batch.Scores[clearPick] == batch.Scores[sparsePick])
                    sparsePick = clearPick;
            }
            cell = cell with { SparseMs = cell.SparseMs + timer.Elapsed.TotalMilliseconds - mark };
            return sparsePick;
        }

        private int[]? AuditCrossChanges(ref CorePlan plan, Batch batch, List<int> extra, int sparsePick)
        {
            double auditStart = timer.Elapsed.TotalMilliseconds;
            CountCrossChanges(batch);
            if (cell.CrossBatches % 16 == 1)
                AuditOutsideSpans(batch, extra);
            if (batch.HasIndependent && cell.DirBatches % 4 == 1)
                AuditDirections(batch, extra);
            var proof = batch.HasIndependent ? PolishFinalist(ref plan, batch, sparsePick) : null;
            cell = cell with { CrossMs = cell.CrossMs + timer.Elapsed.TotalMilliseconds - auditStart };
            return proof;
        }

        private void CountCrossChanges(Batch batch)
        {
            int dir = 0, nearDir = 0, betterDir = 0;
            int countCross = 0, countBase = 0, nearCross = 0, nearBase = 0, betterCross = 0, betterBase = 0;
            for (int i = 0; i < batch.OriginalCount; i++)
            {
                if (i % 8 < 2)
                    continue;
                if (batch.Independent(i))
                {
                    dir++;
                    if (batch.Scores[i] <= batch.Wrong.Length + 2)
                        nearDir++;
                    if (batch.Scores[i] < batch.Wrong.Length)
                        betterDir++;
                    continue;
                }
                if (batch.Coupled(i))
                {
                    countCross++;
                    if (batch.Scores[i] <= batch.Wrong.Length + 2)
                        nearCross++;
                    if (batch.Scores[i] < batch.Wrong.Length)
                        betterCross++;
                }
                else
                {
                    countBase++;
                    if (batch.Scores[i] <= batch.Wrong.Length + 2)
                        nearBase++;
                    if (batch.Scores[i] < batch.Wrong.Length)
                        betterBase++;
                }
            }
            cell = cell with
            {
                DirSamples = cell.DirSamples + dir,
                DirNear = cell.DirNear + nearDir,
                DirBetter = cell.DirBetter + betterDir,
                CrossSamples = cell.CrossSamples + countCross,
                BaseSamples = cell.BaseSamples + countBase,
                CrossNear = cell.CrossNear + nearCross,
                BaseNear = cell.BaseNear + nearBase,
                CrossBetter = cell.CrossBetter + betterCross,
                BaseBetter = cell.BaseBetter + betterBase
            };
        }

        private void AuditOutsideSpans(Batch batch, List<int> extra)
        {
            var spans = CrossSpans(batch.Source, prime);
            int outside = 0, ordinaryOutside = 0, kept = 0, ordinaryKept = 0;
            for (int i = 0; i < batch.OriginalCount; i++)
            {
                if (i % 8 < 2 || batch.Independent(i) || batch.Scores[i] > batch.Wrong.Length + 2)
                    continue;
                var item = batch.Starts.AsSpan(i * 2256, 2256);
                if (!CrossOutsideAll(spans, batch.Source, item, prime))
                    continue;
                if (batch.Coupled(i))
                {
                    outside++;
                    if (batch.Scores[i] <= batch.Wrong.Length)
                        kept++;
                }
                else
                {
                    ordinaryOutside++;
                    if (batch.Scores[i] <= batch.Wrong.Length)
                        ordinaryKept++;
                }
                if ((batch.Coupled(i) ? outside : ordinaryOutside) <= 2)
                    extra.Add(i);
            }
            cell = cell with
            {
                CrossAudits = cell.CrossAudits + 1,
                CrossOutside = cell.CrossOutside + outside,
                BaseOutside = cell.BaseOutside + ordinaryOutside,
                CrossKept = cell.CrossKept + kept,
                BaseKept = cell.BaseKept + ordinaryKept
            };
        }

        // Equal-parent comparison. Count each byte-distinct state once per arm and batch.
        private void AuditDirections(Batch batch, List<int> extra)
        {
            var spans = CrossSpans(batch.Source, prime);
            int[] samples = new int[3], hits = new int[3], tight = new int[3], best = [cell.DirBest, cell.DirCrossBest, cell.DirBaseBest];
            var unique = new HashSet<(int, string)>();
            int[] good2 = new int[3], tight2 = new int[3], tie2 = new int[3], best2 = [4097, cell.SameBest, cell.SecondBest];
            for (int i = 0; i < batch.OriginalCount; i++)
            {
                if (i % 8 < 2)
                    continue;
                int group = batch.Independent(i) ? 0 : batch.Coupled(i) ? 1 : 2;
                samples[group]++;
                if (batch.Scores[i] > batch.Wrong.Length + 4)
                    continue;
                var item = batch.Starts.AsSpan(i * 2256, 2256);
                if (item.SequenceEqual(batch.Source))
                    continue;
                var hash = Convert.ToHexString(SHA256.HashData(item));
                int arm2 = batch.Second.Length == 0 ? 0 : batch.Second[i];
                bool fresh = unique.Add((group, hash));
                bool fresh2 = arm2 > 0 && unique.Add((3 + arm2, hash));
                if (!(fresh || fresh2) || !TwoDirections(spans, batch.Source, item, prime))
                    continue;
                if (fresh2 && RankSecondLeg.ChangedTwice(batch.Source, item, prime))
                {
                    if (++good2[arm2] <= 2)
                        extra.Add(i);
                    if (batch.Scores[i] <= batch.Wrong.Length + 2)
                        tight2[arm2]++;
                    if (batch.Scores[i] <= batch.Wrong.Length)
                        tie2[arm2]++;
                    best2[arm2] = Math.Min(best2[arm2], batch.Scores[i]);
                }
                if (!fresh)
                    continue;
                if (++hits[group] <= 2)
                    extra.Add(i);
                if (batch.Scores[i] <= batch.Wrong.Length + 2)
                    tight[group]++;
                best[group] = Math.Min(best[group], batch.Scores[i]);
            }
            cell = cell with
            {
                SecondChecked = cell.SecondChecked + 2 * batch.MatchedPairs,
                SameGood = cell.SameGood + good2[1],
                SecondGood = cell.SecondGood + good2[2],
                SameTight = cell.SameTight + tight2[1],
                SecondTight = cell.SecondTight + tight2[2],
                SameTie = cell.SameTie + tie2[1],
                SecondTie = cell.SecondTie + tie2[2],
                SameBest = best2[1],
                SecondBest = best2[2]
            };
            cell = cell with
            {
                DirAudits = cell.DirAudits + 1,
                DirChecked = cell.DirChecked + samples[0],
                DirCrossChecked = cell.DirCrossChecked + samples[1],
                DirBaseChecked = cell.DirBaseChecked + samples[2],
                DirGood = cell.DirGood + hits[0],
                DirCrossGood = cell.DirCrossGood + hits[1],
                DirBaseGood = cell.DirBaseGood + hits[2],
                DirTight = cell.DirTight + tight[0],
                DirCrossTight = cell.DirCrossTight + tight[1],
                DirBaseTight = cell.DirBaseTight + tight[2],
                DirBest = best[0],
                DirCrossBest = best[1],
                DirBaseBest = best[2]
            };
        }

        // Leave matched scores intact. Rotate the target gap to include candidates
        // which have more room for a two-coordinate improvement.
        private int[]? PolishFinalist(ref CorePlan plan, Batch batch, int sparsePick)
        {
            int[]? proof = null;
            if (sparsePick >= 0 && batch.Scores[sparsePick] > 0 && cell.SparseBatches % 3 != 0)
            {
                long priorWins = cell.PolishWins, priorTrials = cell.PolishTrials;
                var item = batch.Starts.AsSpan(2256 * sparsePick, 2256).ToArray();
                proof = PolishPair(item, batch.Scores[sparsePick], batch.Source, CrossSpans(batch.Source, prime), prime, batch.Wrong.Length,
                    ref cell, projectedPool, ref plan, ref completion, ref identities);
                cell = cell with
                {
                    SparsePolish = cell.SparsePolish + (cell.PolishTrials - priorTrials),
                    SparseWins = cell.SparseWins + cell.PolishWins - priorWins
                };
                if (batch.UseGrid)
                    cell = cell with
                    {
                        GridPolish = cell.GridPolish + (cell.PolishTrials - priorTrials),
                        GridWins = cell.GridWins + cell.PolishWins - priorWins
                    };
            }
            else if (prime is 3 or 5)
            {
                int goal = batch.Wrong.Length + ((cell.DirBatches % 4) switch { 0 => 3, 1 => 5, 2 => 6, _ => 7 });
                ModularRows[]? spans = null;
                foreach (int i in Enumerable.Range(0, batch.OriginalCount)
                    .Where(i => batch.Independent(i) && batch.Scores[i] > 0 && batch.Scores[i] <= batch.Wrong.Length + 8)
                    .OrderBy(i => Math.Abs(batch.Scores[i] - goal)))
                {
                    var item = batch.Starts.AsSpan(i * 2256, 2256);
                    if (!RankSecondLeg.ChangedTwice(batch.Source, item, prime))
                        continue;
                    spans ??= CrossSpans(batch.Source, prime);
                    if (!TwoDirections(spans, batch.Source, item, prime))
                        continue;
                    proof = PolishPair(item.ToArray(), batch.Scores[i], batch.Source, spans, prime, batch.Wrong.Length, ref cell, projectedPool,
                        ref plan, ref completion, ref identities);
                    break;
                }
            }
            return proof;
        }
    }
}
