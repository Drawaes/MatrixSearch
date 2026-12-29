using System.Security.Cryptography;

internal static partial class RankGpu
{
    private sealed partial class FullRepairRound
    {
        private int[]? ReplayFinalists(ref CorePlan plan, Batch batch, List<int> extra)
        {
            int[]? proof = null;
            var seen = new HashSet<string>();
            bool offered = false, compact = false;
            var ordinary = FullRepairShortlist(batch.Scores, batch.Invalid, batch.OriginalCount);
            foreach (int i in ordinary.Concat(extra.Except(ordinary)))
            {
                bool variant = (i & 1) != 0;
                var bytes = batch.Starts.AsSpan(i * 2256, 2256);
                if (!seen.Add((variant ? "1" : "0") + Convert.ToHexString(SHA256.HashData(bytes))))
                    continue;
                int[] full = Array.ConvertAll(bytes.ToArray(), x => (int)x);
                var residual = FieldResidual(full, prime);
                int score = CountNonzero(residual);
                if (!ordinary.Contains(i))
                    cornerStats = cornerStats with { ModeExtra = cornerStats.ModeExtra + 1 };
                if (corner && SingularCorners(residual, prime) != batch.Invalid[i])
                    throw new InvalidDataException("Mismatched projected blocks");
                if (variant && batch.Bridge && TryBridgeCompletion(batch, full, residual, score) is { } fixedPoint)
                {
                    full = fixedPoint;
                    score = 0;
                }
                if (batch.Scores[i] != CountNonzero(residual))
                    throw new InvalidDataException("Bad CUDA free score");
                cell = variant ? cell with { TrialChecked = cell.TrialChecked + 1 } : cell with { ControlChecked = cell.ControlChecked + 1 };
                if (score != 0 && SingleDefect(residual, prime) && HasProducts(full))
                {
                    int[]? repair = null;
                    for (int a = 0; a < 3 && repair == null; a++)
                        repair = CompleteAxis(full, residual, prime, a);
                    cell = cell with { UnitTests = cell.UnitTests + 1, UnitHits = cell.UnitHits + (repair == null ? 0 : 1) };
                    if (repair != null)
                    {
                        full = repair;
                        score = 0;
                    }
                }
                if (score != 0)
                {
                    if (!HasProducts(full))
                    {
                        cell = cell with { Empty = cell.Empty + 1 };
                        continue;
                    }
                    if (SingleDefect(residual, prime))
                    {
                        cell = variant ? cell with { TrialUnits = cell.TrialUnits + 1 } : cell with { ControlUnits = cell.ControlUnits + 1 };
                        if (batch.Modes != null && i < batch.OriginalCount && !offered &&
                            (cornerStats.UnitOffers < 128 ||
                             cornerStats.UnitNovel * 16 >= cornerStats.UnitOffers || cornerStats.ModeBatches % 8 == 0))
                        {
                            offered = true;
                            long before = completion.Distinct;
                            proof = CompleteDefect(ref plan, new(prime, full, score, ErrorKey(residual)), rng, ref completion, ref identities);
                            cornerStats = cornerStats with
                            {
                                UnitOffers = cornerStats.UnitOffers + 1,
                                UnitNovel = cornerStats.UnitNovel + completion.Distinct - before
                            };
                            if (proof != null)
                                break;
                        }
                        continue;
                    }
                    if (!FullImage(residual, prime))
                    {
                        cell = variant ? cell with { TrialDropped = cell.TrialDropped + 1 } :
                            cell with { ControlDropped = cell.ControlDropped + 1 };
                        continue;
                    }
                    bool record = score < (variant ? cell.TrialBest : cell.ControlBest);
                    cell = variant ? cell with { TrialEligible = cell.TrialEligible + 1, TrialBest = Math.Min(score, cell.TrialBest) } :
                        cell with { ControlEligible = cell.ControlEligible + 1, ControlBest = Math.Min(score, cell.ControlBest) };
                    if (record)
                        cell = cell with { Records = cell.Records + 1 };
                    string key = ErrorKey(residual);
                    if ((i >= batch.OriginalCount || batch.Modes != null && extra.Contains(i)) &&
                        SaveProjection(projectedPool, new(prime, full, score, key),
                            i < batch.OriginalCount ? batch.Modes![i] : CpuModes(residual, prime)))
                        cornerStats = cornerStats with { ProjectionSaves = cornerStats.ProjectionSaves + 1 };
                    if (batch.Modes != null && i < batch.OriginalCount && !compact && extra.Contains(i))
                    {
                        int m = batch.Modes[i];
                        if (RankSmallTensor.Fits([m & 31, m >> 5 & 31, m >> 10]))
                        {
                            compact = true;
                            long before = completion.Distinct;
                            proof = CompleteDefect(ref plan, new(prime, full, score, key), rng, ref completion, ref identities);
                            cornerStats = cornerStats with
                            {
                                ModeFits = cornerStats.ModeFits + 1,
                                ModeNew = cornerStats.ModeNew + completion.Distinct - before
                            };
                            if (proof != null)
                                break;
                        }
                    }
                    bool newIntact = corner && batch.Invalid[i] == 0 && i < batch.OriginalCount &&
                        TrySaveIntact(full, score, key, variant);
                    var solved = TryCompleteOrArchive(full, residual, key, score, record, newIntact);
                    if (solved == null)
                        continue;
                    full = solved;
                }
                if (!HasProducts(full))
                    full = FillProducts(full, prime);
                proof = LiftField(full, prime, out int depth);
                cell = cell with { Hits = cell.Hits + 1, Depth = Math.Max(depth, cell.Depth), Lifts = cell.Lifts + (proof != null ? 1 : 0) };
                if (proof != null)
                    break;
            }
            return proof;
        }

        private int[]? TryBridgeCompletion(Batch batch, int[] full, int[] residual, int score)
        {
            int leak = BridgeLeak(residual, batch.BridgeAxis, batch.BridgeIndex);
            cell = cell with { BridgeChecks = cell.BridgeChecks + 1, Leakage = Math.Min(leak, cell.Leakage) };
            if (cell.BridgeChecks % 8 != 1 && leak != 0)
                return null;

            int d = SliceDeficit(full, prime, batch.BridgeAxis);
            cell = cell with { Deficit = Math.Min(d, cell.Deficit), Improvements = cell.Improvements + (d < cell.Deficit ? 1 : 0) };
            if (d != 0 || score <= 0)
                return null;
            var fixedPoint = CompleteAxis(full, residual, prime, batch.BridgeAxis) ?? throw new Exception("Bridge span mismatch");
            cell = cell with { AxisTests = cell.AxisTests + 1, AxisHits = cell.AxisHits + 1 };
            return fixedPoint;
        }

        private int[]? TryCompleteOrArchive(int[] full, int[] residual, string key, int score, bool record, bool newIntact)
        {
            bool duplicate = pool.Any(x => x.P == prime && x.Key == key);
            bool alternate = duplicate && !newIntact;
            if (alternate)
            {
                cell = cell with { Duplicate = cell.Duplicate + 1 };
                if ((cell.Duplicate & 15) != 0 || PivotKey(full, prime) == PivotKey(pool.First(x => x.P == prime && x.Key == key).Terms, prime))
                    return null;
                cell = cell with { AlternateSpans = cell.AlternateSpans + 1 };
            }
            var groupPool = pool.Where(x => x.P == prime).ToArray();
            var worst = groupPool.OrderByDescending(x => x.Truncated == true).ThenByDescending(x => x.Errors).FirstOrDefault();
            bool room = groupPool.Length < 12;
            if (!room && score > Math.Max(worst!.Errors, worst.Truncated == true ? 24 : 0) && !record && !newIntact)
                return null;
            int[]? solved = null;
            for (int a = 0; a < 3 && solved == null; a++)
            {
                cell = cell with { AxisTests = cell.AxisTests + 1 };
                solved = CompleteAxis(full, residual, prime, a);
            }
            if (solved == null)
            {
                if (duplicate)
                    return null;
                bool truncated = ShiftedTruncation(full, residual, prime, archive);
                if (truncated)
                    cell = cell with { Truncations = cell.Truncations + 1 };
                if (room || (truncated == worst!.Truncated ? score <= worst.Errors : !truncated))
                {
                    if (!room)
                        pool.Remove(worst!);
                    pool.Add(new(prime, full, score, key, Truncated: truncated));
                    cell = cell with { Admitted = cell.Admitted + 1 };
                }
                return null;
            }
            cell = cell with { AxisHits = cell.AxisHits + 1, AlternateHits = cell.AlternateHits + (alternate ? 1 : 0) };
            return solved;
        }

        private bool TrySaveIntact(int[] full, int score, string key, bool variant)
        {
            cornerStats = variant
                ? cornerStats with { TrialValid = cornerStats.TrialValid + 1, TrialBest = Math.Min(score, cornerStats.TrialBest) }
                : cornerStats with { ControlValid = cornerStats.ControlValid + 1, ControlBest = Math.Min(score, cornerStats.ControlBest) };
            bool supported = RankDirection.Find(full, prime) == null;
            cornerStats = cornerStats with
            {
                SupportChecks = cornerStats.SupportChecks + 1,
                SupportPass = cornerStats.SupportPass + (supported ? 1 : 0),
                TrialSupported = variant && supported ? Math.Min(score, cornerStats.TrialSupported) : cornerStats.TrialSupported,
                ControlSupported = !variant && supported ? Math.Min(score, cornerStats.ControlSupported) : cornerStats.ControlSupported
            };
            // Separate budgets keep both low-support witnesses and supported parents.
            var group = intact.Where(x => x.P == prime && x.Supported == supported).OrderByDescending(x => x.Errors).ToArray();
            var same = intact.FirstOrDefault(x => x.P == prime && x.Key == key);
            if (same != null && (!supported || same.Supported))
                return false;
            var old = group.Length >= (supported ? 4 : 2) ? group[0] : null;
            FullEntry? entry;
            if (supported && prime == 5)
            {
                entry = ScreenQuinary(full, score, key, group, ref old);
                if (entry == null)
                    return false;
            }
            else
            {
                bool competitive = old == null || score <= old.Errors;
                DirectionAudit? audit = null;
                if (supported && prime == 3)
                {
                    audit = AuditTernary(full);
                    // Retain two lowest Hamming scores and two entries
                    // selected by the full ternary code audit.
                    if (group.Length >= 4)
                    {
                        var protectedPair = group.OrderBy(v => v.Errors).ThenBy(v => v.Audit?.Violations ?? int.MaxValue).Take(2).ToArray();
                        old = group.Except(protectedPair).MaxBy(v => v.Audit?.Violations ?? int.MaxValue);
                        competitive = score < protectedPair[1].Errors ||
                            score <= Math.Max(64, protectedPair[1].Errors * 3) && audit.Violations < (old!.Audit?.Violations ?? int.MaxValue);
                    }
                }
                if (!competitive)
                    return false;
                entry = new(prime, full, score, key, supported, audit);
            }

            if (same != null)
                intact.Remove(same);
            if (old != null)
                intact.Remove(old);
            intact.Add(entry);
            if (entry.Sample != null)
                cornerStats = cornerStats with { SampleSaves = cornerStats.SampleSaves + 1, RecheckSaved = cornerStats.RecheckSaved + 1 };
            cornerStats = cornerStats with
            {
                Admitted = cornerStats.Admitted + 1,
                SupportSaves = cornerStats.SupportSaves + (supported ? 1 : 0)
            };
            return true;
        }

        private DirectionAudit AuditTernary(int[] full)
        {
            var audit = AuditSupports(full);
            if (audit.Gap != 0)
            {
                RankWitness test = new(audit.Axis, audit.Id);
                if (!witnesses.Contains(test))
                {
                    if (witnesses.Count == 48)
                        witnesses.RemoveAt(0);
                    witnesses.Add(test);
                }
            }
            if (audit.RankOne != 0)
                throw new InvalidDataException("Inconsistent support sieve");
            cornerStats = cornerStats with
            {
                Audits = cornerStats.Audits + 1,
                Passed = cornerStats.Passed + (audit.Gap == 0 ? 1 : 0),
                Fewest = Math.Min(cornerStats.Fewest, audit.Violations),
                SmallestGap = Math.Min(cornerStats.SmallestGap, audit.Gap)
            };
            return audit;
        }

        private FullEntry? ScreenQuinary(int[] full, int score, string key, FullEntry[] group, ref FullEntry? old)
        {
            var sample = RankSampleAudit.Measure(full, prime, 4);
            cornerStats = cornerStats with
            {
                SampleAudits = cornerStats.SampleAudits + 1,
                SampleTested = cornerStats.SampleTested + sample.Tested,
                SampleFailed = cornerStats.SampleFailed + sample.Failed,
                SampleClear = cornerStats.SampleClear + (sample.Gap == 0 ? 1 : 0)
            };
            var low = group.OrderBy(v => v.Errors).ThenBy(v => v.Sample?.Gap ?? 17).Take(2).ToArray();
            bool protect = group.Length < 4 || score < low[1].Errors;
            bool promising = sample.Gap <= 1 || sample.Failed <= 32 || sample.Gap == 2 && sample.Failed <= 64;
            bool within = score <= Math.Max(64, low.LastOrDefault()?.Errors * 3 ?? 0);
            if (!(protect || sample.Gap == 0 || within && promising))
                return null;

            var confirmation = RankSampleAudit.Confirm(full);
            cornerStats = cornerStats with
            {
                Retested = cornerStats.Retested + 1,
                RecheckTested = cornerStats.RecheckTested + confirmation.Tested,
                RecheckFailed = cornerStats.RecheckFailed + confirmation.Failed,
                GapRaised = cornerStats.GapRaised + (confirmation.Gap > sample.Gap ? 1 : 0),
                RecheckClear = cornerStats.RecheckClear + (confirmation.Gap == 0 && sample.Gap == 0 ? 1 : 0),
                ClearRejected = cornerStats.ClearRejected + (confirmation.Gap > 0 && sample.Gap == 0 ? 1 : 0)
            };
            // The two passes need not see the same words. Either may expose a
            // worse gap. Count encounters at equal effort, including rediscoveries.
            static (int Gap, int Failures, int Errors) Quality(RankSampleAudit.Result first,
                RankSampleAudit.Result second, int errors) =>
                (Math.Max(first.Gap, second.Gap), first.Failed + second.Failed, errors);
            if (group.Length >= 4)
                old = group.Except(low).MaxBy(v => Quality(v.Sample!, v.Confirmation!, v.Errors))!;
            bool competitive = protect || (within || sample.Gap == 0 && confirmation.Gap == 0) &&
                Quality(sample, confirmation, score).CompareTo(Quality(old!.Sample!, old.Confirmation!, old.Errors)) < 0;
            if (!competitive)
                return null;
            var coverage = Cover(full);
            if (!protect && sample.Gap == 0 && confirmation.Gap == 0 &&
               (coverage.Failed != 0 || !coverage.Complete) && old?.Coverage is { Complete: true, Failed: 0 })
                return null;
            return new(prime, full, score, key, Supported: true, Sample: sample, Confirmation: confirmation, Coverage: coverage);
        }

        private RankSampleAudit.Coverage Cover(int[] terms)
        {
            double start = timer.Elapsed.TotalMilliseconds;
            var v = RankSampleAudit.Exhaust(terms, 5);
            cornerStats = cornerStats with
            {
                CoverAttempts = cornerStats.CoverAttempts + 1,
                CoverChecked = cornerStats.CoverChecked + (v.Complete ? 1 : 0),
                CoverClear = cornerStats.CoverClear + (v.Complete && v.Failed == 0 ? 1 : 0),
                CoverWords = cornerStats.CoverWords + (v.Complete ? v.Tested : 0),
                CoverMs = cornerStats.CoverMs + timer.Elapsed.TotalMilliseconds - start
            };
            return v;
        }
    }
}
