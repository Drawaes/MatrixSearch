internal static partial class RankGpu
{
    // Reserve a floor for each route. Only discrete progress competes
    // for the remaining 20 points. Charge wall time including preparation.
    private static readonly double[] CoreFloors = [2, 2, 9, 0, 21, .5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 10, 0, 4, 10.5, 9];
    private static readonly double[] CorePrior = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 6, 0, 1, 5, 3];
    private static double[] CoreShares(CorePlan plan)
    {
        double[] shares = new double[24];
        double total = 20 + plan.Credit.Sum();
        for (int i = 0; i < shares.Length; i++)
            shares[i] = CoreFloors[i] + 20 * (CorePrior[i] + plan.Credit[i]) / total;
        // The exact rank of the fixed target is 16 over both F3 and F5.
        // Slot 5 now runs only full-tensor Schur completions. The old
        // field, space, block and pencil ledgers remain in the checkpoint.
        if (plan.Arms[21].Ms >= 600000 && !plan.Repair.Fields.Any(t => t.Hits > 0))
        {
            shares[22] += shares[21] - 3;
            shares[21] = 3;
        }
        if (plan.Arms[22].Ms >= 600000 && !plan.Full.Cells.Any(t => t.Hits > 0))
        {
            shares[4] += shares[22] - 5;
            shares[22] = 5;
        }
        bool stagnant = plan.Pivots.Fields.Sum(t => t.Same48) >= 4000 &&
            !plan.Pivots.Fields.Any(t => t.Changed48 > 0 || t.Hits > 0);
        if (stagnant && plan.Full.Corners.Sum(t => t.Ms) < 300000)
        {
            shares[22] += shares[23] - 3;
            shares[23] = 3;
        }
        else if ((stagnant || plan.Arms[23].Ms >= 900000) && !plan.Pivots.Fields.Any(t => t.Hits > 0))
        {
            shares[4] += shares[23] - 3;
            shares[23] = 3;
        }
        if (plan.Projection.Pairs >= 200 && plan.Projection.Wins <= plan.Projection.Losses && plan.Projection.Identities == 0)
        {
            shares[4] += shares[19] - 2;
            shares[19] = 2;
        }
        foreach (int i in new[] { 16, 17 })
            if (plan.Arms[i].Visits > 0 && plan.Arms[i].Ms - plan.Baseline[i] >= 180000 &&
                plan.Arms[i].ReleasedLoss is >= .999 && plan.Plateau.Repeats > 0 && plan.Plateau.ControlEscapes == 0)
            {
                shares[4] += shares[i] - 1;
                shares[i] = 1;
            }
        var motion = plan.Pivots.Motion.Fields;
        if (stagnant && motion.Sum(t => t.Admitted) >= 2 &&
           (motion.Sum(t => t.Attempts) <= 120 || motion.Sum(t => t.Admitted) * 16 >= motion.Sum(t => t.Attempts)))
        {
            // Reward changes in the pencil ranks only while new profiles
            // keep arriving. Return the budget if this family saturates.
            double extra = Math.Min(4, Math.Max(0, shares[4] - 12));
            shares[4] -= extra;
            shares[23] += extra;
        }
        var watch = plan.Full.Corners[0];
        if (stagnant && watch.WatchPairs > 0 &&
           (watch.WatchFinals < 48 || watch.WatchWins > watch.WatchLosses && watch.WatchTrialRank <= watch.WatchControlRank &&
             watch.WatchTrialErrors <= watch.WatchControlErrors * 1.15))
        {
            double extra = Math.Min(4, Math.Max(0, shares[4] - 12));
            shares[4] -= extra;
            shares[22] += extra;
        }
        if (stagnant && motion.Sum(t => t.Attempts) >= 150)
        {
            // Retire an unsuccessful moment correction after the paired trial.
            var split = plan.Continuous?.Routes.Skip(9).ToArray() ?? [];
            long pairs = split.Sum(x => x.Pairs);
            bool useful = split.Any(x => x.Reconstructions > 0 ||
                x.Pairs >= 64 && x.ReleasedBetter > x.ReleasedWorse && x.Followup < x.Control);
            double extra = Math.Min(Math.Max(0, shares[4] - 12), pairs < 1024 ? 2 : useful ? 1 : 0);
            shares[4] -= extra;
            shares[14] += extra;
        }
        if (stagnant && motion.Sum(t => t.Attempts) >= 200)
        {
            var cuts = plan.Pivots.Cuts.Fields;
            double extra = Math.Min(Math.Max(0, shares[4] - 12), cuts.Sum(x => x.Ms) < 45000 || cuts.Sum(x => x.CertifiedProbes) < 12000 || cuts.Any(x => x.Modular > 0) ? 4 : 1);
            shares[4] -= extra;
            shares[23] += extra;
        }
        // Retain exploratory sampling on the full tensor.
        if (stagnant && motion.Sum(t => t.Attempts) >= 200)
        {
            void Cap(int arm, double cap)
            {
                double give = Math.Max(0, shares[arm] - cap);
                shares[arm] -= give;
                shares[19] += give * .60;
                shares[4] += give * .40;
            }
            if (!plan.Repair.Fields.Any(t => t.Hits > 0) && plan.Arms[21].Ms >= 600000)
                Cap(21, 1);
            if (plan.Endpoints is { } endpoints && endpoints.Repeated > 50 * endpoints.UniqueSources && plan.Arms[6].Visits - plan.Arms[6].LastRecord >= 10000)
                Cap(6, .5);
            var corners = plan.Full.Corners;
            long eligible = corners.Sum(c => c.SpanEligible + c.GaugeEligible);
            if (eligible < 512 && corners.Sum(c => c.GaugeAttempts) < 1024 ||
               corners.Sum(c => c.SpanBetter + c.GaugeWins) > corners.Sum(c => c.SpanWorse + c.GaugeLosses) &&
               corners.Sum(c => c.SpanEligibleErrors + c.GaugeErrors) <= 1.15 * corners.Sum(c => c.SpanEligibleControlErrors + c.GaugeControlErrors))
            {
                double trial = Math.Min(5, Math.Max(0, shares[19] - 8));
                shares[19] -= trial;
                shares[22] += trial;
            }
        }
        // Fund more full-span repairs once the archive produces near
        // candidates. Keep the general portfolio above its exploration floor.
        var cutStats = plan.Full.Ranks64.Stats;
        if (cutStats.Batches >= 24 && cutStats.Best <= 25 && cutStats.Close >= cutStats.Batches && cutStats.Skipped == 0)
        {
            double more = Math.Min(2.5, Math.Max(0, shares[4] - 21));
            shares[4] -= more;
            shares[22] += more;
        }
        return shares;
    }
    private static CorePlan UpgradeCore(CorePlan plan)
    {
        if (plan.AllocationVersion == 9 && plan.Arms.Length == 24)
            return plan;
        if (plan.AllocationVersion == 8 && plan.Arms.Length == 24 && plan.Credit.Length == 24)
        {
            // Drop obsolete scheduling credit only. Preserve historical work
            // and the observation baselines of active experiments.
            var credit = plan.Credit.ToArray();
            foreach (int i in new[] { 3, 5, 7, 15, 18, 20 })
            {
                if (!double.IsFinite(credit[i]) || credit[i] < 0 || credit[i] > 24)
                    throw new InvalidDataException("Invalid legacy credit");
                credit[i] = 0;
            }
            return plan with { AllocationVersion = 9, Credit = credit };
        }
        if (plan.AllocationVersion >= 8 || plan.Arms.Length is not (5 or 8 or 10 or 11 or 12 or 15 or 18 or 20 or 21 or 22 or 23 or 24))
            throw new InvalidDataException("Unknown core allocation");
        var arms = plan.Arms.Select(a => a with { TargetMs = a.Ms })
            .Concat(new CorePlan().Arms.Skip(plan.Arms.Length)).ToArray();
        return plan with
        {
            AllocationVersion = 9,
            Arms = arms,
            Families = plan.Arms.Length == 5 ? DiverseFamilies(plan.Families) : plan.Families,
            Baseline = arms.Select(a => a.Ms).ToArray(),
            Credit = new double[24]
        };
    }

    private static int NextCore(CorePlan plan)
    {
        var shares = CoreShares(plan);
        for (int i = 0; i < shares.Length; i++)
            if (shares[i] > 0 && plan.Arms[i].Visits == 0)
                return i;
        return Enumerable.Range(0, shares.Length).Where(i => shares[i] > 0).MaxBy(i => plan.Arms[i].TargetMs - plan.Arms[i].Ms);
    }

    private static CorePlan ChargeCore(CorePlan plan, int index, CoreArm result, double ms, double? reward = null)
    {
        ms = Math.Max(.01, ms);
        var shares = CoreShares(plan);
        var arms = (CoreArm[])plan.Arms.Clone();
        arms[index] = result with { Ms = result.Ms + ms, Visits = result.Visits + 1 };
        for (int i = 0; i < arms.Length; i++)
            arms[i] = arms[i] with { TargetMs = arms[i].TargetMs + ms * shares[i] / 100 };
        double fade = Math.Exp(-ms / 300000);
        var credit = Array.ConvertAll(plan.Credit, x => x * fade);
        if (CorePrior[index] > 0)
            credit[index] = Math.Min(24, credit[index] + (reward ?? (result.Records > plan.Arms[index].Records ? 8 : 0)));
        return plan with { Arms = arms, Credit = credit, Rounds = plan.Rounds + (index == 4 ? 0 : 1) };
    }

    private static void ValidateCore(CorePlan plan)
    {
        ValidateSkew(plan.Skew);
        _ = CoreFixture.Value;
        _ = CoreCertificates.Checked.Value;
        if (plan.Targets.Length != 24 || plan.Targets.Any(t => t.Visits < 0 || t.Loss is { } loss && (!double.IsFinite(loss) || loss < 0) ||
                t.Parent is { } v && (v.Length != 13 * Width || v.Any(x => !float.IsFinite(x)))) ||
           plan.Arms.Length != 24 || !plan.Arms.Select(a => a.Name).SequenceEqual(new CorePlan().Arms.Select(a => a.Name)) ||
           plan.Targets.Sum(t => t.Visits) != plan.Arms[10].Visits ||
           plan.Credit.Length != 24 || plan.Credit.Where((x, i) => !double.IsFinite(x) || x < 0 || x > 24 || CorePrior[i] == 0 && x != 0).Any() ||
           plan.Pencil is { Cursor: < 0 or >= 1357 } or { Best: < 0 or > 7 } ||
           plan.Pencil?.Queue is { } q && (q.Chart is < 0 or > 1357 || q.Match < 0 || q.Basis < 0 ||
               q.Digits?.Any(x => x is < 0 or >= 729) == true) ||
           plan.Pencil?.Recent is { } cache && (cache.Length != 1357 || cache.Any(z => z?.Length > 96)) ||
           plan.Pilot is { } pilot && (pilot.Checks < 0 || pilot.Visits < pilot.Checks || pilot.Keys?.Length > 2048 ||
               pilot.Matched > pilot.Checks || pilot.Better + pilot.Worse > pilot.Matched || pilot.Coverage is < 0 or > 16) ||
           plan.Wide is { Best: < 0 or > 47 } or { Recent.Length: > 2048 } or { Pool.Length: > 6 } ||
           plan.Wide?.Pool?.Any(p => (uint)p.Axis >= 3 || p.Rank is < 31 or > 47 || p.Pairs.Length != 31 * 32 ||
               p.Pairs.Any(z => (uint)z > 2) || p.Known is { } seen && (seen.Length % 32 != 0 || seen.Any(z => (uint)z > 2))) == true ||
           plan.GeneralWins.Length != 48 || plan.GeneralWins.Any(n => n < 0) || plan.GeneralWins.Sum() != plan.Arms[4].Records ||
           plan.Baseline.Length != 24 || plan.Baseline.Where((v, i) => !double.IsFinite(v) || v < 0 || v > plan.Arms[i].Ms).Any() ||
           plan.Rounds < 0 || plan.Arms.Where((_, i) => i != 4).Sum(a => a.Visits) != plan.Rounds ||
           plan.Spaces?.Pool?.Any(t => t.P is not (3 or 5) || (uint)t.Axis >= 3 || t.Pairs.Length != 112 ||
               t.Pairs.Any(v => v < 0 || v >= t.P) || t.Partial is { } partial &&
               (partial.Length > 360 || partial.Length % 24 != 0 || partial.Any(v => v < 0 || v >= t.P))) == true ||
           plan.Blocks?.Pool?.Any(t => t.P is not (3 or 5) || t.Values.Length != 360 || t.Values.Any(v => v < 0 || v >= t.P) ||
               CoreErrors(t.Values, t.P) != t.Errors) == true ||
           plan.Arms.Any(a => a.Visits < 0 || a.Starts < 0 || a.Ms < 0 || a.TargetMs < 0 ||
               !double.IsFinite(a.Ms + a.TargetMs) || a.LastRecord > a.Visits ||
               a.Parent != null && (a.Parent.Length != 15 * Width || a.Parent.Any(x => !float.IsFinite(x))) ||
               a.Released != null && (a.Released.Length != 47 * Width || a.Released.Any(x => !double.IsFinite(x)) ||
                   a.ReleasedLoss == null || Math.Abs(Loss(a.Released) - a.ReleasedLoss.Value) > 1e-8 * Math.Max(1, a.ReleasedLoss.Value)) ||
               a.Leader != null && (a.Leader.Length != 47 * Width || a.Leader.Any(x => !double.IsFinite(x)) ||
                   a.Best == null || Math.Abs(Loss(a.Leader) - a.Best.Value) > 1e-8 * Math.Max(1, a.Best.Value))) ||
           !plan.Fields.Select(f => f.P).SequenceEqual(new[] { 3, 5 }) ||
           plan.Fields.Sum(f => f.Visits) != plan.Arms[3].Visits ||
           plan.Fields.Any(f => f.Errors is < 0 or > 513 || f.FreeTrial?.Invalid == true || f.BlockTrial?.Invalid == true || f.Leader is { } x &&
               (x.Length != 360 || x.Any(v => v < 0 || v >= f.P))) ||
           plan.Families.Length > 14 || plan.Recent.Length > 1024 ||
           plan.Families.Select(f => f.Mask).Concat(plan.Recent).Any(m => (m >> 48) != 0 || CoreSlots(m).Length != 16))
            throw new InvalidDataException("Invalid core search checkpoint");
        Pencils.ValidateDeficient(plan);
        Pencils.ValidateExact(plan.Two, plan.Arms[12], 2);
        Pencils.ValidateExact(plan.Three, plan.Arms[13], 3);
        ValidateContinuous(plan);
        Pencils.ValidateNine(plan.Nine, plan.Arms[15]);
        CheckFreeze(plan);
        ValidateExperiments(plan);
        Pencils.ValidateExtensions(plan);
        ValidateRepair(plan);
        ValidateFull(plan);
        Borders.Validate(plan.Border);
        Section.Validate(plan.Sections);
        Coupled.Validate(plan.Coupled);
        ValidatePivots(plan);
    }

    private static object? CoreSummary(CorePlan? plan)
    {
        if (plan == null)
            return null;
        var shares = CoreShares(plan);
        double total = Math.Max(.001, plan.Arms.Sum(a => a.Ms) - plan.Baseline.Sum());
        var s = plan.Spaces ?? new();
        var b = plan.Blocks ?? new();
        var e = plan.Endpoints ?? new();
        var pen = plan.Pencil ?? new();
        var wide = plan.Wide ?? new();
        return new
        {
            plan.Rounds,
            plan.Pruned,
            plan.GeneralWins,
            skew = plan.Skew,
            plan.AllocationVersion,
            plan.ResidualAdmissions,
            plan.ResidualRepeats,
            plan.OriginalRejected,
            exact2 = Pencils.ExactSummary(plan.Two, 2),
            exact3 = Pencils.ExactSummary(plan.Three, 3),
            continuous = plan.Continuous?.Summary(),
            fixedCore = Pencils.FixedCoreProof(),
            retiredRoutes = new[] { "modular", "space", "blocks", "nine", "groupSums", "extensions", "exact2", "pencil", "target14", "wide", "deficient", "exact3", "cyclic", "transpose", "coupled", "parents", "sections" },
            retiredPairs = Pencils.RetiredPairs(),
            border = new
            {
                plan.Border.Stats,
                plan.Border.Visits,
                plan.Border.Wide,
                plan.Border.WideVisits,
                plan.Border.WideOrigin,
                pool = plan.Border.Pool.Length,
                solutions = plan.Border.Solutions.Length
            },
            parents = new { plan.Sections.Parents.Cells, plan.Sections.Parents.Visits },
            sections = new { plan.Sections.Stats, plan.Sections.Visits, open = plan.Sections.Open.Length, solutions = plan.Sections.Solutions.Length },
            coupled = new { plan.Coupled.Trials, plan.Coupled.Visits, plan.Coupled.Ms, identities = plan.Coupled.Identities.Length },
            pivotIdentity = new
            {
                plan.Pivots.Fields,
                cuts = new
                {
                    plan.Pivots.Cuts.Fields,
                    jobs = plan.Pivots.Cuts.Jobs.Select(x => new { x.P, x.Target, x.Release, x.After, terms = x.Fixed.Length / 48 })
                },
                motion = new { plan.Pivots.Motion.Fields, profiles = plan.Pivots.Motion.Pool.Select(q => new { q.P, q.Profile }) },
                pool = plan.Pivots.Pool.Select(v => new { v.P, terms = v.Terms.Length / 48 })
            },
            free47 = new
            {
                plan.Full.Support,
                cuts = plan.Full.Ranks64.Stats,
                cutErrors = plan.Full.Ranks64.Bank.Select(v => v.Errors),
                supported = plan.Full.Supported.Select(v => v.Errors),
                plan.Full.Cells,
                plan.Full.Cubic,
                plan.Full.Corners,
                plan.Full.Completion,
                projected = plan.Full.Projected.Select(v => new { v.Entry.P, v.Entry.Errors, v.Deficit, v.Modes }),
                witnesses = plan.Full.Witnesses.Length,
                intact = plan.Full.Intact.Select(v => new { v.P, v.Errors, v.Supported, v.Audit, v.Sample, v.Confirmation, v.Coverage }),
                pool = plan.Full.Pool.Select(v => new { v.P, v.Errors, v.Truncated })
            },
            pairRepair = new { plan.Repair.Covered, plan.Repair.Fields },
            extensions = Pencils.ExtensionReport(plan.Extensions),
            groupSums = plan.Sums,
            projection = plan.Projection.Report(),
            plateau = plan.Plateau.Report(),
            retiredTriples = new { sets = 9253, directions = 1119613, basic = 1448, survivors = 0 },
            nine = Pencils.NineSummary(plan.Nine),
            freezes = plan.FreezeRoutes.Select((t, i) => new
            {
                plan.Arms[i + 16].Name,
                t.Tested,
                t.Pruned,
                t.Repeats,
                t.Admitted,
                t.Covered,
                t.MinVolume,
                t.Mask,
                t.Digest,
                t.SupportTrials,
                t.SupportAdmitted,
                t.SupportRepeats,
                t.SupportPairs,
                t.SupportMinimum,
                supportRecord = t.SupportBest is { } sb ? Math.Sqrt(sb) / 8 : (double?)null,
                controlRecord = t.ControlBest is { } cb ? Math.Sqrt(cb) / 8 : (double?)null,
                perSecond = t.Admitted * 1000 / Math.Max(1, plan.Arms[i + 16].Ms)
            }),
            deficient = Pencils.DeficientSummary(plan.Deficient),
            widePilot = plan.Pilot?.Summary(),
            retiredPencils = new { full = 26173, oneFull = 13562, queue = 1357, representatives = 38, branchTests = 618192 },
            retired14 = CoreCertificates.Checked.Value,
            target14 = plan.Targets.Select((t, i) => new
            {
                mask = OpenMasks[i],
                t.Visits,
                relativeError = t.Loss.HasValue ? Math.Sqrt(t.Loss.Value) / 8 : (double?)null
            }),
            anchors = CoreFixture.Value.Anchors.Length,
            pencil = new
            {
                cases = 1357,
                pen.Cursor,
                pen.Queue,
                pen.Visits,
                pen.Matches,
                pen.Failed,
                pen.Bases,
                pen.Repeats,
                pen.Partial,
                pen.Cached,
                pen.Pruned,
                pen.Full,
                pen.Rejected,
                pen.Controls,
                pen.Solved,
                pen.Best,
                pen.Directions,
                pen.Hits,
                pen.Lifts
            },
            wideSearch = new
            {
                wide.Directions,
                wide.Repeats,
                wide.Best,
                wide.BestOutside,
                wide.Hits,
                wide.Lifts,
                wide.Splits,
                wide.Controls,
                wide.Constructed,
                wide.Additional,
                wide.BestExtra,
                wide.Certified,
                wide.Exhausted,
                wide.SplitGains,
                wide.ControlGains,
                wide.BestCoverage,
                wide.Paired,
                wide.Matched,
                wide.SplitMs,
                wide.ControlMs,
                wide.SplitBetter,
                wide.ControlBetter,
                pool = (wide.Pool ?? []).Select(x => new { x.Axis, x.Rank, x.Outside, x.Baseline, x.Bound, x.Extra, x.Coverage })
            },
            families = plan.Families,
            recent = plan.Recent.Length,
            plan.ExcludedHits,
            plan.WideMutations,
            plan.IndependentMasks,
            plan.Crossovers,
            spaces = new
            {
                s.Directions,
                s.Repeated,
                s.Truncated,
                s.Outside,
                s.RankPruned,
                s.Crosses,
                s.Best,
                s.BestNovel,
                s.Expanded,
                s.FromBlocks,
                s.PairChecked,
                s.PairPruned,
                s.Rebuilt,
                s.Retired,
                s.Hits,
                s.Lifts,
                pool = s.Pool?.Length ?? 0,
                byField = (s.Pool ?? []).GroupBy(t => (t.P, t.Axis))
                .Select(g => new { g.Key.P, g.Key.Axis, rank = g.Max(t => t.Independent), novel = g.Max(t => t.Novel) })
            },
            blocks = new
            {
                b.TailOne,
                b.TailTwo,
                b.TailPass,
                b.TailSolved,
                b.BestOne,
                b.BestTwo,
                b.Twelve,
                b.Thirteen,
                b.Fourteen,
                b.Fifteen,
                b.Checks,
                b.Exterior,
                b.Equality,
                b.Cached,
                b.FromSpaces,
                b.Confined,
                b.Tested,
                b.NewParents,
                b.Fresh,
                b.Hits,
                b.Lifts,
                b.FiveRedirected,
                b.FiveRelaxed,
                b.FiveRejected,
                pool = b.Pool?.Length ?? 0,
                byField = (b.Pool ?? []).GroupBy(t => t.P).Select(g => new
                {
                    p = g.Key,
                    errors = g.Min(t => t.Errors),
                    defects = g.Min(t => t.Defects),
                    novel = g.Max(t => t.Novel),
                    liftErrors = g.Min(t => t.LiftErrors)
                })
            },
            endpoints = new { e.Rational, e.Laurent, e.Charts, e.Grid, e.Flips, e.Profiles, e.UniqueSources, e.Repeated },
            fields = plan.Fields.Select(f => new { f.P, f.Visits, f.Errors, f.Hits, f.Lifts, f.Depth, f.RankRejections, f.FreeTrial, f.BlockTrial }),
            arms = plan.Arms.Select((a, i) => new
            {
                Name = i == 5 ? "schur" : a.Name,
                a.Visits,
                a.Starts,
                a.Ms,
                targetPercent = shares[i],
                actualPercent = 100 * (a.Ms - plan.Baseline[i]) / total,
                credit = plan.Credit[i],
                a.Records,
                a.LastRecord,
                a.Polished,
                a.NearFits,
                a.BestMasked,
                a.BestMask,
                a.Releases,
                a.ReleaseGains,
                releasedError = a.ReleasedLoss.HasValue ? Math.Sqrt(a.ReleasedLoss.Value) / 8 : (double?)null,
                relativeError = a.Best.HasValue ? Math.Sqrt(a.Best.Value) / 8 : (double?)null
            })
        };
    }

    private static int[]? RunCoreRound(Progress state, int index, int seed, int round, int count, Progress[]? history = null, Candidate[]? population = null)
    {
        var plan = state.Core!;
        var arm = plan.Arms[index];
        var rng = new Random(unchecked(seed + round * 104729 + index * 3191));
        var timer = System.Diagnostics.Stopwatch.StartNew();
        double ms = 0;
        int[]? result;
        if (index == 0 && SkewDue(plan, arm.Visits))
            result = SkewRound(ref plan, rng, count, ref arm, ref ms);
        else if (index == 23)
            result = PivotRound(ref plan, history ?? [state], ref arm, rng);
        else if (index == 22)
            result = FullRound(ref plan, history ?? [state], ref arm, rng, count);
        else if (index == 21)
            result = NewRepair(ref plan, history ?? [state], rng, ref arm, count);
        else if (index == 20)
            result = Pencils.ExtensionRound(ref plan, ref arm, rng, count, state.Index);
        else if (index == 18)
            result = Pencils.GroupRound(ref plan, ref arm, rng, count, state.Index);
        else if (index == 19)
        {
            result = ProjectionRound(ref plan, ref arm, state, population, rng, round, ref ms);
            if (result == null && arm.Visits % 5 == 0)
                result = RefineBalanced(ref plan, ref arm, population ?? [], rng, round, ref ms);
        }
        else if (index == 12 || index == 13)
            result = Pencils.ExactRound(ref plan, ref arm, rng, count, index - 10, state.Index);
        else if (index == 15)
            result = Pencils.NineRound(ref plan, ref arm, rng, count);
        else if (index is 16 or 17)
            result = FreezeRound(ref plan, history ?? [state], index, rng, count, ref arm, ref ms);
        else if (index == 14)
            result = ContinuousRound(ref plan, ref arm, rng, round);
        else if (index == 10)
            throw new InvalidOperationException("Frozen repair targets retired");
        else if (index == 11)
            result = Pencils.DeficientRound(ref plan, ref arm, rng, count);
        else if (index == 8)
            result = Pencils.Round(ref plan, ref arm, rng);
        else if (index == 9)
            result = Wide.Round(ref plan, ref arm, rng);
        else if (index == 5)
            result = Borders.Round(ref plan, ref arm);
        else if (index == 7)
            result = BlockRound(ref plan, rng, count, ref arm);
        else if (index == 3)
            result = FieldCore(ref plan, rng, count, ref arm, ref ms);
        else
        {
            var chart = index == 6 ? EndpointChart(ref plan, history ?? [state], rng) : null;
            result = NumericalCore(ref plan, index, rng, index == 6 ? Math.Min(count, 1024) : count, ref arm, ref ms, chart, null, out _);
        }
        // Only proof-producing work, new independent directions and discrete
        // records receive adaptive time. Numerical records keep their floors.
        var old = state.Core!;
        double reward = index switch
        {
            23 when plan.Pivots.Fields.Sum(f => f.Hits) > old.Pivots.Fields.Sum(f => f.Hits) => 16,
            22 when plan.Full.Cells.Sum(f => f.Hits) > old.Full.Cells.Sum(f => f.Hits) => 16,
            21 when plan.Repair.Fields.Sum(f => f.Hits) > old.Repair.Fields.Sum(f => f.Hits) => 16,
            20 when plan.Extensions.Results.Hits > old.Extensions.Results.Hits => 16,
            20 when plan.Extensions.Results.OriginalErrors < Math.Min(7, old.Extensions.Results.OriginalErrors) => 4,
            18 when plan.Sums.Hits > old.Sums.Hits => 16,
            12 when plan.Two!.Hits > (old.Two?.Hits ?? 0) => 16,
            15 when plan.Nine!.State.Hits > (old.Nine?.State.Hits ?? 0) => 16,
            12 when plan.Two!.OriginalErrors < Math.Min(7, old.Two?.OriginalErrors ?? 513) => 4,
            15 when plan.Nine!.State.OriginalErrors < Math.Min(7, old.Nine?.State.OriginalErrors ?? 513) => 4,
            3 or 7 when arm.Records > old.Arms[index].Records => 6,
            _ => 0
        };
        state.Core = ChargeCore(plan, index, arm, timer.Elapsed.TotalMilliseconds, result != null ? 24 : reward);
        if (result != null && (result.Length != 47 * Width || !HasProducts(result) || !Exact(result)))
            throw new InvalidOperationException("Invalid core certificate");
        return result;
    }
}
