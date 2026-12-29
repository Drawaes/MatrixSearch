using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    internal const int Width = 48;
    internal const string DefaultSource = "fixtures/rank48.json";
    private static readonly string[] Modes = ["deletion", "random", "paired", "reduction", "rebuild", "orbit4", "expand", "compression", "augment", "shear", "sparse", "cyclic", "jacobian", "exchange", "dense", "dyadic", "blocks", "merged", "orbit-fit"];

    [LibraryImport("matrix_rank", EntryPoint = "rank_refine")]
    private static unsafe partial int Fit(double* factors, int* masks, int* policies, int rank, int count, int sweeps, int cycles, double penalty,
        double* losses, int* steps, float* milliseconds, double* endpoint, double* endpointLoss);

    internal sealed record Candidate(int Rank, int Round, int Lane, int Mask, int Sweep, string Mode, double Loss, double[] Factors, int Policy = 0,
        int? ParentRound = null, int? DeletedTerm = null, Ancestry? Trace = null);
    private sealed record Batch(double[] Factors, int[] Masks, int[] Families, double[] Losses, int[] Steps)
    {
        internal int[] Policies { get; } = new int[Masks.Length];
        internal bool[] Lift { get; } = new bool[Masks.Length];
        internal bool[] Shear { get; } = new bool[Masks.Length];
        internal bool[] Repeatable { get; } = new bool[Masks.Length];
        internal Candidate?[] Parents { get; } = new Candidate?[Masks.Length];
        internal Candidate?[] Donors { get; } = new Candidate?[Masks.Length];
        internal string?[] Operations { get; } = new string?[Masks.Length];
        internal int[] Arms { get; } = new int[Masks.Length];
        internal List<Candidate> Transfers { get; } = [];
        internal int IslandWidth { get; set; }
        internal double SolverMs { get; set; }
        internal int ColonyWidth { get; set; }
        internal int MainCount => Masks.Length - 2 * (IslandWidth + ColonyWidth);
        internal static Batch Create(int count, int rank) =>
            new(new double[count * rank * Width], new int[count], new int[count], new double[count], new int[count]);
    }
    internal sealed record Options(int Seed, int Walks, int Sweeps, int[] Ranks, string? Source, double Penalty = 0,
        bool Portfolio = false, bool Blind = false, string[]? WarmStarts = null, bool Explore = false);
    internal sealed record Checkpoint(Options Options, int Rounds, Candidate?[][] Elites, double Seconds, Progress[]? History = null,
        Budget? Schedule = null, ArchiveMark? Archive = null, int? Solved = null, LiveState? Live = null);

    internal static double[] Load(string path) =>
        DyadicGpu.Pack(OrbitSearch.Read(path)).Select(value => value / (double)DyadicRules.Grid).ToArray();

    private static int Sign(int mask, int index)
    {
        int leg = index / 16;
        int row = leg * 4 + index / 4 % 4;
        int column = (leg + 1) % 3 * 4 + index % 4;
        return ((mask >> row ^ mask >> column) & 1) == 0 ? 1 : -1;
    }


    private static unsafe double Solve(Batch batch, int rank, int sweeps, double penalty = 0, Batch? endpoint = null, int cycles = 1)
    {
        if (endpoint != null)
        {
            if (endpoint.Factors.Length != batch.Factors.Length || endpoint.Masks.Length != batch.Masks.Length)
                throw new ArgumentException("Endpoint batch must match the input");
            batch.Masks.CopyTo(endpoint.Masks, 0);
            batch.Families.CopyTo(endpoint.Families, 0);
            batch.Policies.CopyTo(endpoint.Policies, 0);
            batch.Parents.CopyTo(endpoint.Parents, 0);
            batch.Donors.CopyTo(endpoint.Donors, 0);
            batch.Operations.CopyTo(endpoint.Operations, 0);
            batch.Arms.CopyTo(endpoint.Arms, 0);
            Array.Fill(endpoint.Steps, sweeps * cycles);
        }
        fixed (double* factors = batch.Factors, losses = batch.Losses)
        fixed (double* terminal = endpoint?.Factors, terminalLoss = endpoint?.Losses)
        fixed (int* masks = batch.Masks, steps = batch.Steps, policies = batch.Policies)
        {
            float milliseconds = 0;
            int status = Fit(factors, masks, policies, rank, batch.Masks.Length, sweeps, cycles, penalty, losses, steps, &milliseconds,
                terminal, terminalLoss);
            if (status != 0) throw new InvalidOperationException($"CUDA rank solver failed with status {status}");
            batch.SolverMs = milliseconds;
            return milliseconds;
        }
    }

    internal static readonly double[] NegativeTarget = Array.ConvertAll(Formulas.Target(4), x => (double)-x);

    internal static double Loss(ReadOnlySpan<double> values, Span<double> residual = default)
    {
        double result = 0;
        // Accumulate each output coordinate in term order, and square in the original scalar order.
        Span<double> row = stackalloc double[16];
        for (int index = 0; index < 4096; index += 16)
        {
            var a = Vector256.LoadUnsafe(ref NegativeTarget[index]);
            var b = Vector256.LoadUnsafe(ref NegativeTarget[index + 4]);
            var c = Vector256.LoadUnsafe(ref NegativeTarget[index + 8]);
            var d = Vector256.LoadUnsafe(ref NegativeTarget[index + 12]);
            int i = index / 256, j = 16 + index / 16 % 16;
            for (int offset = 0; offset < values.Length; offset += Width)
            {
                var ab = Vector256.Create(values[offset + i] * values[offset + j]);
                ReadOnlySpan<double> output = values.Slice(offset + 32, 16);
                a += ab * Vector256.LoadUnsafe(in output[0]);
                b += ab * Vector256.LoadUnsafe(in output[4]);
                c += ab * Vector256.LoadUnsafe(in output[8]);
                d += ab * Vector256.LoadUnsafe(in output[12]);
            }
            a.StoreUnsafe(ref row[0]);
            b.StoreUnsafe(ref row[4]);
            c.StoreUnsafe(ref row[8]);
            d.StoreUnsafe(ref row[12]);
            for (int k = 0; k < 16; k++)
            {
                if (!residual.IsEmpty) residual[index + k] = -row[k];
                result += row[k] * row[k];
            }
        }
        return result;
    }

    private static double PeakTermNorm(double[] factors)
    {
        double peak = 0;
        for (int offset = 0; offset < factors.Length; offset += Width)
            peak = Math.Max(peak, TermNorm(factors, offset));
        return peak;
    }

    internal const int Scale = 720720;

    private static int RoundFraction(double value)
    {
        double distance = double.PositiveInfinity;
        int best = 0;
        for (int denominator = 1; denominator <= 16; denominator++)
        {
            int numerator = (int)Math.Round(value * denominator);
            double error = Math.Abs(value - numerator / (double)denominator);
            if (error >= distance) continue;
            best = numerator * (Scale / denominator);
            distance = error;
        }
        return best;
    }

    private static string Fraction(int value)
    {
        int divisor = (int)BigInteger.GreatestCommonDivisor(value, Scale);
        return divisor == Scale ? (value / divisor).ToString() : $"{value / divisor}/{Scale / divisor}";
    }

    internal static bool Exact(int[] factors)
    {
        BigInteger scale = BigInteger.Pow(Scale, 3);
        int[] target = Formulas.Target(4);
        for (int index = 0; index < 4096; index++)
        {
            BigInteger value = 0;
            for (int offset = 0; offset < factors.Length; offset += Width)
                value += (BigInteger)factors[offset + index / 256] * factors[offset + 16 + index / 16 % 16] * factors[offset + 32 + index % 16];
            if (value != scale * target[index]) return false;
        }
        return true;
    }

    internal static int[]? Reconstruct(double[] factors)
    {
        int[] rounded = new int[factors.Length];
        for (int normalize = 0; normalize <= 3; normalize++)
        {
            bool valid = true;
            for (int offset = 0; offset < factors.Length && valid; offset += Width)
            {
                double[] multipliers = [1, 1, 1];
                if (normalize > 0)
                {
                    int carry = normalize - 1;
                    for (int leg = 0; leg < 3; leg++)
                    {
                        if (leg == carry) continue;
                        double peak = 0;
                        for (int index = 0; index < 16; index++) peak = Math.Max(peak, Math.Abs(factors[offset + leg * 16 + index]));
                        if (!(peak > 0)) return null;
                        multipliers[leg] = 1 / peak;
                        multipliers[carry] *= peak;
                    }
                }
                for (int leg = 0; leg < 3 && valid; leg++)
                {
                    bool nonzero = false;
                    for (int index = 0; index < 16; index++)
                    {
                        int position = offset + leg * 16 + index;
                        double value = factors[position] * multipliers[leg];
                        if (!double.IsFinite(value) || Math.Abs(value) > 64) { valid = false; break; }
                        rounded[position] = RoundFraction(value);
                        nonzero |= rounded[position] != 0;
                    }
                    valid &= nonzero;
                }
            }
            if (valid && Exact(rounded)) return rounded;
        }
        return null;
    }

    private static void SaveSolution(string directory, Candidate candidate, int[] rounded)
    {
        string[] Leg(int term, int leg) => rounded.AsSpan(term * Width + 16 * leg, 16).ToArray().Select(Fraction).ToArray();
        string origin = $"Direct fit ({candidate.Mode}), rank {candidate.Rank}, round {candidate.Round}, lane {candidate.Lane}, sweep {candidate.Sweep}";
        var terms = Enumerable.Range(0, candidate.Rank).Select(term => new { U = Leg(term, 0), V = Leg(term, 1), W = Leg(term, 2) });
        string file = candidate.Rank == 48 ? "best.json" : $"improvement-{candidate.Rank}.json";
        Program.Save(Path.Combine(directory, file), new { Side = 4, Origin = origin, Terms = terms });
        DyadicGpuSearch.Verify(directory);
    }

    internal static void SaveLiveSolution(string directory, int round, int[] proof)
    {
        if (proof.Length == 0 || proof.Length % Width != 0 || !Exact(proof))
            throw new InvalidDataException("Invalid live promotion");
        SaveSolution(directory, new(proof.Length / Width, round, -1, 0, 0, "live", 0,
            Array.ConvertAll(proof, x => x / (double)Scale)), proof);
    }

    private static Candidate Inspect(Batch batch, int lane, int rank, int round)
    {
        double[] factors = batch.Factors.AsSpan(lane * rank * Width, rank * Width).ToArray();
        double loss = Loss(factors);
        if (!double.IsFinite(loss) || !double.IsFinite(batch.Losses[lane]) || Math.Abs(loss - batch.Losses[lane]) > 1e-9 * Math.Max(1, loss))
            throw new InvalidOperationException("CPU/CUDA residual mismatch");
        Candidate item = new(rank, round, lane, batch.Masks[lane], batch.Steps[lane], Modes[batch.Families[lane]], loss, factors, batch.Policies[lane]);
        int arm = batch.Arms[lane];
        return Link(item, batch.Parents[lane], arm == 0 ? batch.Operations[lane] ?? item.Mode : ArmNames[arm - 1], arm, batch.Donors[lane]);
    }

    internal static void SeedCampaign(string directory)
    {
        if (Directory.EnumerateFileSystemEntries(directory).Any())
            throw new InvalidOperationException("Choose an empty output directory or use --resume");
        using FileStream file = new(Path.Combine(directory, "run.lock"), FileMode.CreateNew, FileAccess.Write, FileShare.None);
        File.Copy(DefaultSource, Path.Combine(directory, "source.json"));
        Options options = new(20261213, 1024, 256, PortfolioRanks, DefaultSource, Portfolio: true, Explore: true);
        Program.Save(Path.Combine(directory, "checkpoint.json"), new Checkpoint(options, 0,
            PortfolioRanks.Select(_ => Array.Empty<Candidate>()).ToArray(), 0, PortfolioRanks.Select(_ => new Progress()).ToArray()));
    }

    internal static void Run(string[] args)
    {
        bool blind = args[0] == "rank-gpu-blind";
        bool useLive = false, skip47 = false;
        bool portfolio = !blind;
        string directory = blind ? "results/rank-blind" : "results/rank-gpu";
        string? sourcePath = blind ? null : DefaultSource;
        List<string> parentPaths = [];
        List<string> warmPaths = [];
        List<string> injections = [];
        int[] ranks = blind ? [48] : PortfolioRanks;
        int seed = 20261213, walks = 1024, sweeps = 256, rounds = int.MaxValue;
        double minutes = 15, penalty = 0;
        DateTime? deadline = null;
        bool resume = false, customized = false, explore = !blind;
        int symmetrySeconds = 0;
        bool useCore = false;
        for (int index = 1; index < args.Length; index++)
        {
            string option = args[index];
            if (blind && option is "--rank" or "--source" or "--parents" or "--warm-start") throw new ArgumentException("The blind benchmark fixes rank 48 and forbids source formulas");
            if (option == "--resume") { resume = true; continue; }
            if (option == "--core" && !blind) { useCore = true; continue; }
            if (option == "--live" && !blind) { useLive = true; continue; }
            if (option == "--skip-47" && !blind) { skip47 = true; continue; }
            if (++index >= args.Length) throw new ArgumentException($"Missing value for {option}");
            string value = args[index];
            if (option == "--symmetry-seconds" && !blind)
            {
                symmetrySeconds = int.Parse(value);
                if (symmetrySeconds <= 0) throw new ArgumentOutOfRangeException(nameof(symmetrySeconds));
                continue;
            }
            if (option is not ("--minutes" or "--days" or "--until-utc" or "--rounds" or "--output" or "--inject")) customized = true;
            switch (option)
            {
                case "--rank":
                    portfolio = value == "portfolio";
                    ranks = portfolio ? PortfolioRanks : ParseRanks(value);
                    break;
                case "--explore" when !blind:
                    explore = value switch { "on" => true, "off" => false, _ => throw new ArgumentException("Use --explore on or off") };
                    break;
                case "--seed": seed = int.Parse(value); break;
                case "--walks": walks = int.Parse(value); break;
                case "--sweeps": sweeps = int.Parse(value); break;
                case "--source": sourcePath = value == "none" ? null : value; break;
                case "--parents": parentPaths.Add(value); break;
                case "--warm-start": warmPaths.Add(value); break;
                case "--inject" when !blind: injections.Add(value); break;
                case "--minutes": minutes = double.Parse(value); break;
                case "--days": minutes = 1440 * double.Parse(value); break;
                case "--until-utc": deadline = DateTimeOffset.Parse(value).UtcDateTime; break;
                case "--penalty": penalty = double.Parse(value); break;
                case "--rounds": rounds = int.Parse(value); break;
                case "--output": directory = value; break;
                default: throw new ArgumentException($"Unknown rank-gpu option {option}");
            }
        }
        if (resume && customized) throw new ArgumentException("Resume uses the checkpoint's solver settings");
        if (!resume && injections.Count > 0) throw new ArgumentException("--inject requires --resume");
        if (walks is < 4 or > 8192 || sweeps is < 1 or > 4096 || rounds < 1 || !double.IsFinite(minutes) || minutes <= 0 ||
            minutes >= (DateTime.MaxValue - DateTime.UtcNow).TotalMinutes ||
            !(penalty >= 0 && penalty <= 1))
            throw new ArgumentOutOfRangeException(nameof(args));
        directory = Path.GetFullPath(directory);
        Directory.CreateDirectory(directory);
        if (!resume && Directory.EnumerateFileSystemEntries(directory).Any()) throw new InvalidOperationException("Choose an empty output directory or --resume");
        using FileStream runLock = new(Path.Combine(directory, "run.lock"), resume ? FileMode.OpenOrCreate : FileMode.CreateNew, FileAccess.Write, FileShare.None);
        string checkpointPath = Path.Combine(directory, "checkpoint.json"), sourceCopy = Path.Combine(directory, "source.json");
        Checkpoint checkpoint;
        bool fallback = false;
        if (resume)
        {
            checkpoint = LoadCheckpoint(checkpointPath, out fallback);
            if (checkpoint.Options.Blind != blind || blind && (checkpoint.Options.Explore || checkpoint.Options.Source != null || checkpoint.Options.WarmStarts is { Length: > 0 } ||
                !checkpoint.Options.Ranks.SequenceEqual(new[] { 48 })))
                throw new InvalidDataException("Benchmark and search checkpoints are separate");
            if (checkpoint.Options.Portfolio && !checkpoint.Options.Ranks.SequenceEqual(PortfolioRanks))
                throw new InvalidDataException("Unexpected portfolio ranks");
            if (checkpoint.Options.Walks is < 4 or > 8192 || checkpoint.Options.Sweeps is < 1 or > 4096 ||
                checkpoint.Options.Ranks.Length is < 1 or > 15 || checkpoint.Options.Ranks.Any(rank => rank is < 34 or > 48) ||
                checkpoint.Options.Ranks.Distinct().Count() != checkpoint.Options.Ranks.Length ||
                !(checkpoint.Options.Penalty >= 0 && checkpoint.Options.Penalty <= 1) ||
                checkpoint.Elites.Length != checkpoint.Options.Ranks.Length || checkpoint.Rounds < 0)
                throw new InvalidDataException("Invalid rank checkpoint");
            for (int slot = 0; slot < checkpoint.Elites.Length; slot++)
            {
                Candidate?[] elites = checkpoint.Elites[slot];
                if (elites.Length > PopulationLimit) throw new InvalidDataException("Invalid rank population");
                foreach (Candidate? elite in elites)
                    if (elite != null && !ValidCandidate(elite, checkpoint.Options.Ranks[slot]))
                        throw new InvalidDataException("Invalid saved candidate");
            }
            if (!checkpoint.Options.Portfolio && Directory.EnumerateFiles(directory, "improvement-*.json").Any())
                throw new InvalidOperationException("This run already saved an exact candidate");
        }
        else
        {
            if (ranks.Length == 1 && ranks[0] == 48) sourcePath = null;
            if (sourcePath != null) File.Copy(sourcePath, sourceCopy);
            Progress[] initial = ranks.Select(_ => new Progress()).ToArray();
            foreach (string path in parentPaths) ImportParents(path, ranks, initial);
            Candidate[][] imported = ImportWarmStarts(warmPaths, ranks, initial, explore, sweeps, penalty);
            checkpoint = new(new(seed, walks, sweeps, ranks, sourcePath, penalty, portfolio, blind, warmPaths.ToArray(), explore), 0, imported, 0, initial);
        }
        Options settings = checkpoint.Options;
        LiveState? live = checkpoint.Live ?? (useLive ? new LiveState() : null);
        if (skip47 && live == null) throw new ArgumentException("--skip-47 requires a live campaign");
        if (skip47) live!.Allocation.Exclude47();
        skip47 = live?.Allocation.Skip47 == true;
        if (live != null && (useCore || symmetrySeconds > 0 || !settings.Portfolio || !settings.Explore || blind))
            throw new ArgumentException("--live requires an exploratory portfolio without --core or a symmetry trial");
        Budget budget = checkpoint.Schedule ?? new();
        if (settings.Portfolio) budget.Restore(checkpoint.Rounds - (checkpoint.History?.FirstOrDefault()?.Core?.Rounds ?? 0));
        double[]? source = settings.Source == null ? null : Load(sourceCopy);
        if (symmetrySeconds > 0 && (!settings.Portfolio || !settings.Explore || source?.Length != 48 * Width))
            throw new ArgumentException("Symmetry trials require the exploratory portfolio and a rank-48 source");
        Candidate[][] population = checkpoint.Elites.Select(group => group.OfType<Candidate>().OrderBy(item => item.Loss).ToArray()).ToArray();
        Progress[] history = checkpoint.History ?? settings.Ranks.Select(_ => new Progress
        {
            Starts = (long)checkpoint.Rounds * settings.Walks,
            Deletions = (long)checkpoint.Rounds * ((settings.Walks + 3) / 4),
            Probes = (long)checkpoint.Rounds * (settings.Walks / 4)
        }).ToArray();
        if (history.Length != population.Length || history.Any(item => !(item.Gain >= 0 && item.Gain <= 1) ||
            item.Starts < 0 || item.Deletions < 0 || item.Reductions < 0 || item.Probes < 0 || (item.LearnedMask & ~0xeee) != 0))
            throw new InvalidDataException("Invalid rank allocation history");
        if (useCore) history[0].Core ??= new();
        if (history[0].Core is { } corePlan)
        {
            if (!settings.Portfolio || !settings.Explore || settings.Ranks[0] != 47)
                throw new InvalidOperationException("Core search requires the exploratory rank portfolio");
            history[0].Core = UpgradeCore(corePlan);
            ValidateCore(history[0].Core!);
            history[0].Core = Wide.CertifyParents(RefreshSpacePool(history[0].Core!));
        }
        for (int slot = 0; slot < history.Length; slot++)
        {
            if (history[slot].PairOrder is { } savedOrder && !savedOrder.Order().SequenceEqual(Enumerable.Range(0, settings.Ranks[slot])))
                throw new InvalidDataException("Invalid pairing order");
            Progress item = history[slot];
            if (!(item.StructuralCredit is >= 0 and <= 1) || item.WindowFits < 0 || item.WindowVisits < item.WindowFits)
                throw new InvalidDataException("Invalid structural allocation history");
            UpgradeTiers(item);
            if (item.LastWave < -1 || item.LastWave > item.Visits || item.PeakAttempts < 0 ||
                item.PeakConversions < 0 || item.PeakConversions > item.PeakAttempts ||
                item.LastPeakVisit < 0 || item.LastPeakVisit > item.Visits || item.Breakthroughs < 0 ||
                item.WaveStarts < 0 || item.WaveWins < 0 || item.JacobianBatches < 0 ||
                !(item.JacobianMs >= 0 && double.IsFinite(item.JacobianMs)) ||
                !ValidRefinement(item.Jacobian) || !ValidRefinement(item.Secondary))
                throw new InvalidDataException("Invalid saved refinement state");
            if (item.PendingWave is Wave w && (w.Remaining is < 1 or > 3 || !(w.Gain > 0 && w.Gain <= 1) ||
                !ValidCandidate(w.Seed, settings.Ranks[slot]))) throw new InvalidDataException("Invalid saved propagation seed");
            if (item.TierCursor < 0 || item.TierCursor >= NormLimits.Length || item.DryBatches < 0 ||
                !double.IsFinite(item.Credit) || !(item.YieldRate >= 0 && item.YieldRate <= 1) ||
                !(item.LongYield >= 0 && item.LongYield <= 1) || item.Extensions < 0 || item.Archived < 0 ||
                item.Arms.Length != 3 || item.Arms.Any(a => a == null || a.Starts < 0 || a.Wins < 0 ||
                a.Wins > a.Starts || a.DescendantWins < 0 || a.DryStarts < 0 || a.DryStarts > a.Starts ||
                !(a.Reward >= 0 && a.Reward <= 1) ||
                !(a.LongReward >= 0 && a.LongReward <= 1)))
                throw new InvalidDataException("Invalid adaptive allocation");
            if (!ValidFields(item.Fields, settings.Ranks[slot])) throw new InvalidDataException("Invalid modular population");
            ValidateResearch(item, settings.Ranks[slot]);
            ValidateOrbitFits(item, settings.Ranks[slot]);
            if (item.OrbitFields.Length > 40 || item.OrbitTurns < 0 ||
               item.OrbitFields.DistinctBy(w => (w.Prime, w.Plan)).Count() != item.OrbitFields.Length)
                throw new InvalidDataException("Bad orbit field history");
            foreach (var walk in item.OrbitFields) ValidateOrbitWalk(walk);
            RestoreLocal(item);
            RestoreObjectives(item);
            RestoreFrontier(item);
            if (settings.Ranks[slot] == 47 && item.Audits.Length == 0)
                ImportReleaseProgress(item, Path.Combine(directory, "release-progress-47.json"));
            RestoreAudits(item, settings.Ranks[slot]);
            if (settings.Ranks[slot] == 47)
                ImportTenProgress(item, Path.Combine(directory, "release-progress-10.json"));
            if (!ValidIsland(item.Sparse, settings.Ranks[slot], SparseMode) || !ValidIsland(item.Cyclic, settings.Ranks[slot], CyclicMode) ||
                !ValidIsland(item.Dense, settings.Ranks[slot], DenseMode) || !ValidIsland(item.Dyadic, settings.Ranks[slot], DyadicMode))
                throw new InvalidDataException("Invalid independent population");
            if (item.Visits < 0 || item.Stale < 0 || item.ConsecutiveTraps < 0 || item.Parents.Count > ParentLimit ||
                item.Tiers.Length != NormLimits.Length || item.Tiers.Any(tier => tier == null || tier.Starts < 0 ||
                    tier.Stale < 0 || !ValidRefinement(tier.Jacobian) || !double.IsFinite(tier.RefinementRate) || tier.RefinementRate < 0 ||
                    !double.IsFinite(tier.Gain) || tier.Gain is < 0 or > 1) ||
                item.Parents.Any(entry => !ValidParent(entry, settings.Ranks[slot])))
                throw new InvalidDataException("Invalid saved compression state");
        }
        if (injections.Count > 0)
        {
            Candidate[][] extra = ImportWarmStarts(injections, settings.Ranks, settings.Ranks.Select(_ => new Progress()).ToArray(), false);
            for (int slot = 0; slot < population.Length; slot++)
            {
                if (extra[slot].Length == 0) continue;
                if (settings.Ranks[slot] == 48) throw new ArgumentException("Rank 48 cannot receive injected candidates");
                Inject(population, history, slot, extra[slot]);
            }
        }
        int[] order = Enumerable.Range(0, settings.Ranks.Length).OrderByDescending(slot => settings.Ranks[slot]).ToArray();
        var scheduledRanks = settings.Portfolio ? settings.Ranks[..OrdinarySlots] : settings.Ranks;
        var scheduledHistory = settings.Portfolio ? history[..OrdinarySlots] : history;
        Candidate? Best(int slot) => population[slot].FirstOrDefault();
        int completed = checkpoint.Rounds;
        double[]? recovered = settings.Portfolio ? RestoreIdentity(directory, checkpoint.Solved) : null;
        int? verifiedRank = recovered?.Length / Width;
        if (recovered != null) source = Promote(recovered, completed, population, history, verifiedRank != checkpoint.Solved);
        using StartIndex? archive = settings.Explore ? new(directory, checkpoint.Archive, settings.Ranks, history) : null;
        if (!resume || archive != null && checkpoint.Archive == null)
        {
            Program.Save(checkpointPath, checkpoint with { Archive = archive?.Mark, History = history, Elites = population });
            if (archive != null) File.Delete(Path.Combine(directory, StartIndex.FileName + ".import"));
        }
        RecordStore? records = settings.Portfolio && archive != null ? new(directory, archive.Mark.Id, settings.Seed) : null;
        if (records != null)
            foreach (int slot in order)
            {
                int r = settings.Ranks[slot];
                if (r >= (verifiedRank ?? 48) || (skip47 && r == 47)) continue;
                population[slot] = records.Recover(r, population[slot], history[slot]);
                records.CaptureRank(r, completed, population[slot], history[slot]);
            }
        using CheckpointWriter writer = new(checkpointPath, completed);
        live?.Initialize(population, completed, directory, verifiedRank);
        string stop = Path.Combine(directory, "stop");
        bool cancelled = false;
        Stopwatch timer = Stopwatch.StartNew();
        bool Finished() => verifiedRank != null && (!settings.Portfolio || verifiedRank <= OrdinaryFloor);
        Checkpoint Snapshot() => new(settings, completed, population, checkpoint.Seconds + timer.Elapsed.TotalSeconds,
            history, settings.Portfolio ? budget : null, archive?.Mark, settings.Portfolio ? verifiedRank : null, live);
        void PromoteLive(int[] proof)
        {
            int rank = proof.Length / Width;
            if (rank >= (verifiedRank ?? 48)) return;
            SaveLiveSolution(directory, completed, proof);
            verifiedRank = rank;
            source = Promote(proof, completed, population, history, true);
            Console.WriteLine($"Verified rank {rank} at round {completed}");
        }
        bool verifiedControl = false;
        if (resume && settings.Ranks.Contains(48) && File.Exists(Path.Combine(directory, "best.json")))
        {
            if (settings.Ranks.Length == 1) throw new InvalidOperationException("This run already saved an exact control");
            DyadicGpuSearch.Verify(directory);
            verifiedControl = true;
        }
        ConsoleCancelEventHandler handler = (_, eventArgs) => { eventArgs.Cancel = true; Volatile.Write(ref cancelled, true); };
        DateTime started = DateTime.UtcNow;
        SymmetryTrial? trial = symmetrySeconds > 0 && verifiedRank == null ? new(started, symmetrySeconds) : null;
        if (deadline != null) minutes = Math.Max(0, (deadline.Value - started).TotalMinutes);
        int deferredReports = 0;
        bool reported = false;
        void Status(string phase, string? error = null)
        {
            double seconds = checkpoint.Seconds + timer.Elapsed.TotalSeconds;
            bool published = Program.SaveStatus(Path.Combine(directory, "status.json"), new
            {
                deferredReports,
                phase,
                pid = Environment.ProcessId,
                updatedUtc = DateTime.UtcNow,
                startedUtc = started,
                deadlineUtc = started.AddMinutes(minutes),
                settings,
                completedRounds = completed,
                savedRounds = writer.Saved,
                seconds,
                totalStarts = history.Sum(item => item.Starts) + (history[0].Core?.Arms.Where((_, i) => i != 4).Sum(a => a.Starts) ?? 0),
                coreSearch = CoreSummary(history[0].Core),
                live = live?.Summary(),
                symmetryTrial = trial,
                gpuBudget = settings.Portfolio ? Tracks.Select((name, track) => new
                {
                    name,
                    targetPercent = 100 * budget.Targets[track] / Math.Max(1e-9, budget.Milliseconds.Sum()),
                    milliseconds = budget.Milliseconds[track],
                    batches = budget.Batches[track],
                    actualPercent = 100 * budget.Milliseconds[track] / Math.Max(1e-9, budget.Milliseconds.Sum())
                }) : null,
                allocation = order.Select(slot => new { rank = settings.Ranks[slot], history = Summary(history[slot]), populationSize = population[slot].Length }),
                blindBenchmark = blind ? (verifiedControl ? "passed" : phase == "running" ? "running" : "unsolved") : null,
                verifiedRank,
                verifiedControl,
                scheduledRanks = skip47 ? scheduledRanks.Where(r => r < 47).ToArray() : scheduledRanks,
                focusRank = settings.Portfolio && verifiedRank > OrdinaryFloor ? verifiedRank - 1 : null,
                indexedStarts = archive?.Mark.Rows,
                recoveredPreviousCheckpoint = fallback,
                records = records?.Summary(),
                normLimits = NormLimits,
                normCandidates = population.SelectMany(NormSummary),
                boundedCandidates = population.Select(group => group.FirstOrDefault(item => FitsScale(item.Factors)))
                    .OfType<Candidate>().Select(item => new
                    {
                        item.Rank,
                        item.Mode,
                        item.Round,
                        item.Loss,
                        item.Policy,
                        item.Trace,
                        relativeError = Math.Sqrt(item.Loss) / 8,
                        peakTermNorm = PeakTermNorm(item.Factors),
                        normRatio = NormRatio(item.Factors),
                        geometry = item.Rank >= 45 ? Geometry(item.Factors) : (ProductGeometry?)null
                    }),
                compactCandidates = population.Where(group => group.Length > 0).Select(group =>
                    group.MinBy(item => CompactScore(item.Factors, item.Loss))!).Select(item => new
                    {
                        item.Rank,
                        item.Mode,
                        item.Round,
                        item.Loss,
                        item.Policy,
                        peakTermNorm = PeakTermNorm(item.Factors),
                        fitsNormalizedMagnitude = FitsScale(item.Factors)
                    }),
                byStrategy = population.SelectMany(group => group.DistinctBy(item => item.Mode)).Select(item => new { item.Rank, item.Mode, item.Loss, peakTermNorm = PeakTermNorm(item.Factors) }),
                bestNumerical = Enumerable.Range(0, population.Length).Select(Best).Select(item => item == null ? null : new
                {
                    item.Rank,
                    item.Round,
                    item.Lane,
                    item.Mode,
                    item.Mask,
                    item.Sweep,
                    item.Policy,
                    item.ParentRound,
                    item.DeletedTerm,
                    item.Trace,
                    squaredError = item.Loss,
                    normRatio = NormRatio(item.Factors),
                    relativeError = Math.Sqrt(item.Loss) / 8,
                    peakTermNorm = PeakTermNorm(item.Factors),
                    geometry = item.Rank >= 45 ? Geometry(item.Factors) : (ProductGeometry?)null
                }),
                error,
                scope = "Checkpoint factors are numerical approximations. Only independently verified identities count as discoveries."
            }, intermediate: reported && phase == "running");
            if (published) reported = true;
            else if (++deferredReports == 1)
                Console.Error.WriteLine("Status replacement blocked. Continuing with the last published report until the next update.");
        }
        Console.CancelKeyPress += handler;
        try
        {
            var audits = new ReleaseWorker();
            // Resume queued endpoints even if the restored rank or a stop file prevents another live round.
            while (live?.TakeWorkerProof() is { } pendingProof) PromoteLive(pendingProof);
            Status("running");
            double nextReport = 0, nextCoreStatus = 0;
            while (!Finished() && completed - checkpoint.Rounds < rounds && timer.Elapsed.TotalMinutes < minutes &&
                (deadline == null || DateTime.UtcNow < deadline) && !Volatile.Read(ref cancelled) && !File.Exists(stop))
            {
                int? previousRank = verifiedRank;
                if (live != null && verifiedRank is null or 47)
                {
                    trial?.End(directory);
                    int slot = live.NextSlot(verifiedRank);
                    int rank = settings.Ranks[slot];
                    double start = timer.Elapsed.TotalMilliseconds;
                    List<Candidate> additions = [];
                    var result = live.Round(slot, completed, settings, history[slot], population[slot], additions, verifiedRank);
                    if (additions.Count > 0)
                    {
                        population[slot] = SelectPopulation(population[slot].Concat(additions), history[slot]);
                        records?.CaptureRank(rank, completed, population[slot], history[slot]);
                    }
                    archive?.Commit();
                    budget.Record(slot, skip47 || verifiedRank == 47 ? [0, 100, 0, 0, 0, 0] : [60, 40, 0, 0, 0, 0], result.DeviceMs);
                    if (result.Proof is { } proof) PromoteLive(proof);
                    live.PromoteResearch(completed, population, history, ref verifiedRank, ref source);
                    completed++;
                    live.Elapsed[slot] += timer.Elapsed.TotalMilliseconds - start;
                    writer.Save(Snapshot(), final: previousRank != verifiedRank);
                    if (timer.Elapsed.TotalSeconds >= nextReport || previousRank != verifiedRank)
                    {
                        Status("running");
                        Console.WriteLine($"Round {completed}, live visits {string.Join('/', live.Visits)}, walks {live.Walk.Walks}");
                        nextReport = timer.Elapsed.TotalSeconds + 5;
                    }
                    continue;
                }
                if (settings.Explore) audits.Tick(history, settings.Ranks, verifiedRank ?? 48);
                bool focused = trial is { EndedUtc: null } && DateTime.UtcNow < trial.UntilUtc && verifiedRank == null;
                if (!focused) trial?.End(directory);
                bool coreActive = live == null && !focused && verifiedRank == null && history[0].Core != null;
                int coreIndex = coreActive ? NextCore(history[0].Core!) : 4;
                double coreStarted = timer.Elapsed.TotalMilliseconds;
                if (coreIndex != 4)
                {
                    long improvements = history[0].Core!.Projection.Improvements;
                    var proof = RunCoreRound(history[0], coreIndex, settings.Seed, completed, 4096, history, population[0]);
                    var arm = history[0].Core!.Arms[coreIndex];
                    bool released = arm.ReleasedLoss is { } freeLoss && (arm.Best == null || freeLoss < arm.Best);
                    var bestCore = released ? arm.Released : arm.Leader;
                    double? coreLoss = released ? arm.ReleasedLoss : arm.Best;
                    if (proof != null)
                    {
                        var identity = new Candidate(47, completed, -1, 0, 0, "core-" + arm.Name, 0, Array.ConvertAll(proof, x => x / (double)Scale));
                        SaveSolution(directory, identity, proof);
                        verifiedRank = 47;
                        source = Promote(proof, completed, population, history, true);
                        Console.WriteLine($"Verified rank 47 from {arm.Name} at round {completed}");
                    }
                    else if (coreIndex == 19 && history[0].Core!.Projection.Improvements > improvements)
                    {
                        var bounded = history[0].Core!.Projection.Champions.OfType<Candidate>();
                        population[0] = SelectPopulation(population[0].Concat(bounded), history[0]);
                        records?.CaptureRank(47, completed, population[0], history[0]);
                    }
                    else if (bestCore != null && coreLoss < (Best(0)?.Loss ?? double.MaxValue))
                    {
                        var leader = Link(new(47, completed, -1, 0, 0, "rebuild", coreLoss!.Value, bestCore), null, "core-" + arm.Name);
                        population[0] = SelectPopulation(population[0].Append(leader), history[0]);
                        records?.CaptureRank(47, completed, population[0], history[0]);
                    }
                    completed++;
                    writer.Save(Snapshot(), final: verifiedRank != previousRank);
                    if (timer.Elapsed.TotalSeconds >= nextCoreStatus || proof != null)
                    {
                        Status("running");
                        nextCoreStatus = timer.Elapsed.TotalSeconds + 1;
                    }
                    if (timer.Elapsed.TotalSeconds >= nextReport)
                    {
                        Console.WriteLine($"Round {completed}, core {arm.Name}, {arm.Starts} starts, best full loss {coreLoss:G8}");
                        nextReport = timer.Elapsed.TotalSeconds + 5;
                    }
                    continue;
                }
                int pending = settings.Portfolio ? budget.Pending(scheduledHistory, verifiedRank ?? 48) : -1;
                int[] weights = !settings.Portfolio ? Shares : settings.Explore
                    ? Budget.AdaptiveWeights(scheduledHistory, pending >= 0) : Budget.Weights(scheduledHistory, pending >= 0);
                int prioritySlot = settings.Portfolio && settings.Explore ? WaveSlot(scheduledHistory, completed) : -1;
                int track = prioritySlot >= 0 ? GroupOf(prioritySlot) : settings.Portfolio ? budget.Next(weights) : -1;
                if (focused)
                {
                    prioritySlot = Array.IndexOf(settings.Ranks, OrbitPlans.Value[trial!.NextPlan].Target);
                    track = GroupOf(prioritySlot);
                    // Charge the dedicated trial to its own targets, preserving normal scheduling deficits.
                    weights = new int[Shares.Length];
                    weights[track] = 100;
                }
                if (settings.Portfolio && verifiedRank is int solved)
                    (track, prioritySlot, weights) = PromotedPlan(solved, scheduledHistory, budget, pending, prioritySlot);
                int[] sizes = settings.Portfolio ? Enumerable.Repeat(settings.Walks, order.Length).ToArray() : Allocate(settings.Walks, history);
                int[] active = prioritySlot >= 0 ? [prioritySlot] : settings.Portfolio ? [settings.Explore ? budget.AdaptiveSlot(track, scheduledHistory, pending) : budget.Slot(track, pending)] : order;
                foreach (int slot in active)
                {
                    int rank = settings.Ranks[slot];
                    Candidate[] elites = population[slot];
                    Progress progress = history[slot];
                    double[]? repair = !focused && elites.Length > 0 ? MissingProducts(elites[0]) : null;
                    if (!focused) progress.ConsecutiveTraps = repair == null ? 0 : progress.ConsecutiveTraps + 1;
                    if (repair != null) progress.Traps++;
                    bool compress = track == 5 || !settings.Portfolio && progress.Parents.Any(entry => entry.ChildLoss == null) &&
                        (progress.Visits % (progress.Stalled ? 8 : 32) == 0);
                    double milliseconds;
                    int starts;
                    List<Candidate> candidates;
                    int[]? discovery = null;
                    Candidate? origin = null;
                    if (focused)
                    {
                        candidates = [];
                        milliseconds = OrbitTrial(progress, rank, settings.Seed, completed, candidates, trial);
                        starts = 4 * OrbitSamples;
                    }
                    else if (compress)
                    {
                        (milliseconds, starts, candidates) = Compress(progress, rank, completed);
                    }
                    else
                    {
                        Candidate[] parents = order.Where(other => settings.Ranks[other] > rank && population[other].Length > 0)
                            .Select(other => population[other]).LastOrDefault() ?? [];
                        Candidate[] proven = ProvenParents(progress);
                        if (proven.Length > 0) parents = [.. proven, .. parents];
                        starts = sizes[slot];
                        int lower = Array.IndexOf(settings.Ranks, rank - 1);
                        Candidate[] bridges = settings.Explore && rank < 48 && track != 4
                            ? BridgeSeeds(rank, population, progress.Visits - progress.CompressionBatches, completed) : [];
                        Batch batch = Initialize(settings, completed, rank, source, elites, progress, parents, starts, track == 4,
                            repair != null, lower < 0 ? null : population[lower], bridges);
                        milliseconds = Expand(batch, settings, rank, completed, progress, repair);
                        milliseconds += FitShears(batch, settings, rank, completed, progress);
                        Diversify(batch, rank, completed, settings, progress);
                        Batch endpoint = Batch.Create(starts, rank);
                        milliseconds += Solve(batch, rank, settings.Sweeps, settings.Penalty, endpoint);
                        candidates = InspectBatch(batch, endpoint, rank, completed, progress);
                        RetainIslands(batch, candidates, progress);
                        if (settings.Explore && rank < 48 && track != 4)
                        {
                            RewardArms(batch, elites, candidates, progress);
                            candidates.AddRange(batch.Transfers);
                        }
                    }
                    bool orbit = settings.Explore && settings.Portfolio && verifiedRank == null &&
                        source?.Length == 48 * Width && rank is 46 or 47 && !compress;
                    if (!focused && orbit && (progress.SymmetricVisits == 0 || progress.Visits % 6 == 0))
                    {
                        milliseconds += OrbitTrial(progress, rank, settings.Seed, completed, candidates);
                        starts += 4 * OrbitSamples;
                    }
                    progress.LastBatch = starts;
                    progress.Starts += starts;
                    if (!focused) progress.Visits++;
                    if (!focused && settings.Explore && rank < 48 && !compress && track != 4)
                    {
                        Candidate[] all = elites.Concat(candidates).OrderBy(item => item.Loss).ToArray();
                        bool structural = source?.Length == 48 * Width && verifiedRank == null &&
                            progress.Throttled && all[0].Loss > Near && progress.Visits % 5 == 2;
                        if (structural) progress.DriftRoutes++;
                        else milliseconds += RefineBatch(all, progress, completed, settings.Portfolio, candidates);

                        FieldState field = progress.Fields.MinBy(f => f.Starts)!;
                        discovery = SearchField(field, rank, settings.Seed, source);
                        if (discovery == null)
                        {
                            discovery = RepairNeighborhood(source, rank, progress, settings.Seed, completed, out double cost,
                                history, settings.Ranks, elites, verifiedRank ?? 48, structural);
                            milliseconds += cost;
                            if (discovery != null) origin = new(discovery.Length / Width, completed, -1, 0, 0, "integer neighborhood", 0,
                                Array.ConvertAll(discovery, x => x / (double)Scale));
                        }
                        if (discovery == null)
                        {
                            discovery = ExploreExact(all, progress, completed, candidates);
                            if (discovery != null) origin = new(rank, completed, -1, 0, 0, "discrete reconstruction", 0,
                                Array.ConvertAll(discovery, x => x / (double)Scale));
                        }
                    }
                    if (orbit && discovery == null && rank == 47)
                    {
                        discovery = OrbitFieldTrial(progress, settings.Seed);
                        if (discovery != null)
                            origin = new(discovery.Length / Width, completed, -1, 0, 0, "symmetric modular lift", 0,
                                Array.ConvertAll(discovery, x => x / (double)Scale));
                    }
                    if (settings.Portfolio) budget.Record(track, weights, milliseconds);
                    if (coreActive && history[0].Core is { } plan)
                    {
                        var arm = plan.Arms[4];
                        bool improved = rank is > 0 and < 48 && elites.Length > 0 &&
                            candidates.Any(item => item.Loss < elites[0].Loss);
                        if (improved)
                        {
                            var wins = (long[])plan.GeneralWins.Clone();
                            wins[rank]++;
                            plan = plan with { GeneralWins = wins };
                            arm = arm with { Records = arm.Records + 1, LastRecord = arm.Visits + 1 };
                        }
                        history[0].Core = ChargeCore(plan, 4, arm with { Starts = arm.Starts + starts }, timer.Elapsed.TotalMilliseconds - coreStarted);
                    }
                    List<Candidate> pool = [.. elites, .. candidates];
                    Candidate best = candidates.MinBy(item => item.Loss)!;
                    Candidate compact = candidates.MinBy(item => CompactScore(item.Factors, item.Loss))!;
                    Candidate? bounded = candidates.Where(item => FitsScale(item.Factors)).MinBy(item => item.Loss);
                    HashSet<Candidate> limited = NormLeaders(candidates).OfType<Candidate>().ToHashSet();
                    HashSet<string> families = [];
                    int escalated = 0;
                    foreach (Candidate candidate in candidates.OrderBy(item => item.Loss))
                    {
                        if (discovery != null || rank == 48 && verifiedControl) break;
                        bool near = candidate.Loss <= Near;
                        bool priority = near || candidate == best || candidate == compact || candidate == bounded ||
                            limited.Contains(candidate) || IsStaged(candidate.Policy);
                        if (!families.Add(candidate.Mode) && !priority && !compress) continue;
                        int[]? exact = Reconstruct(candidate.Factors);
                        if (exact == null && priority) exact = Complete(candidate.Factors);
                        if (exact == null && near && candidate.Mode == "orbit-fit") exact = SnapOrbit(candidate.Factors);
                        if (exact == null && near && settings.Explore && rank < 48 && escalated++ < 2)
                            exact = Escalate(candidate.Factors, progress);
                        if (exact == null) continue;
                        if (rank == 48)
                        {
                            SaveSolution(directory, candidate, exact);
                            verifiedControl = true;
                            if (settings.Ranks.Length == 1) verifiedRank = rank;
                        }
                        else (discovery, origin) = (exact, candidate);
                        break;
                    }
                    Candidate[] survivors = population[slot] = SelectPopulation(pool, progress);
                    records?.CaptureRank(rank, completed, survivors, progress);
                    if (focused && discovery == null) continue;
                    if (settings.Explore && rank < 48) RecordGains(scheduledHistory, scheduledRanks, slot, elites, survivors, completed, verifiedRank ?? 48);
                    if (settings.Explore && rank < 48 && !compress && track != 4)
                        CreditProgress(progress, elites, survivors, settings.Portfolio ? milliseconds : 1);
                    if (!compress && track != 4 && rank is >= 42 and <= 47)
                        UpdateTiers(progress, elites, survivors);
                    double previous = elites.Length == 0 ? 64 : elites[0].Loss;
                    double gain = (previous - survivors[0].Loss) / Math.Max(1e-15, previous);
                    progress.Gain = .6 * progress.Gain + .4 * Math.Clamp(gain, 0, 1);
                    progress.Stale = gain > 1e-4 ? 0 : progress.Stale + 1;
                    if (gain > 1e-4) progress.ConsecutiveTraps = 0;
                    if (progress.LearnedMask == 0 || survivors[0].Loss < previous)
                        (progress.LearnedMask, progress.SymmetryScore, progress.PairOrder) = InferSymmetry(survivors[0].Factors);
                    if (discovery != null)
                    {
                        Candidate proof = origin ?? new(rank, completed, -1, 0, 0, "modular lift", 0,
                            Array.ConvertAll(discovery, x => x / (double)Scale));
                        SaveSolution(directory, proof, discovery);
                        verifiedRank = proof.Rank;
                        if (settings.Portfolio) source = Promote(discovery, completed, population, history, true);
                        Console.WriteLine($"Verified rank {proof.Rank} at round {completed}");
                    }
                    if (Finished()) break;
                }
                archive?.Commit();
                foreach (int slot in active)
                    if (!focused && population[slot].Length != 0 && settings.Ranks[slot] < (verifiedRank ?? 49))
                        Capture(settings, history, slot, population[slot]);
                completed++;
                writer.Save(Snapshot(), final: previousRank != verifiedRank);
                if (live == null || timer.Elapsed.TotalSeconds >= nextReport || previousRank != verifiedRank) Status("running");
                if (timer.Elapsed.TotalSeconds >= nextReport)
                {
                    Console.WriteLine($"Round {completed}, best squared errors: {string.Join(", ", order.Where(slot => Best(slot) != null).Select(slot => $"r{settings.Ranks[slot]}={Best(slot)!.Loss:G7}"))}");
                    nextReport = timer.Elapsed.TotalSeconds + 5;
                }
            }
            if (live != null)
            {
                foreach (var exact in live.Drain(population, history, completed)) PromoteLive(exact);
                live.PromoteResearch(completed, population, history, ref verifiedRank, ref source);
            }
            audits.Tick(history, settings.Ranks, verifiedRank ?? (skip47 ? 47 : 48), true);
            trial?.End(directory);
            string phase = Finished() ? "verified" : cancelled || File.Exists(stop) ? "stopped" : "completed";
            writer.Save(Snapshot(), final: true);
            Status(phase);
            Console.WriteLine($"Rank search {phase} after {completed} complete rounds. Exact solution: {verifiedRank.HasValue}");
        }
        catch (Exception exception) { Status("failed", exception.Message); throw; }
        finally { Console.CancelKeyPress -= handler; live?.Dispose(); }
    }

    internal static void Test(string[] args)
    {
        TestCore();
        double[] source = Load(args.Length > 1 ? args[1] : DefaultSource);
        if (Loss(source) != 0 || Reconstruct(source) == null) throw new InvalidOperationException("Bad control");
        double[] damaged = (double[])source.Clone();
        for (int term = 0; term < 48; term++) Array.Clear(damaged, term * Width, 16);
        if (Reconstruct(damaged) != null) throw new InvalidOperationException("Zero factors were accepted");
        Batch control = new(damaged, [0], [0], new double[1], new int[1]);
        Solve(control, 48, 32);
        Candidate restored = Inspect(control, 0, 48, 0);
        int[]? recovered = Reconstruct(restored.Factors);
        if (restored.Sweep == 0 || recovered == null) throw new InvalidOperationException($"CUDA failed rank-48 recovery at loss {restored.Loss}");
        const string directory = "results/rank-gpu-test";
        Directory.CreateDirectory(directory);
        SaveSolution(directory, restored, recovered);
        TestEndurance(source, Path.Combine(directory, "best.json"));
        TestResearch(source);
        TestRepair(source);
        double[] rational = (double[])source.Clone();
        for (int index = 0; index < 16; index++)
        {
            rational[index] /= 3;
            rational[16 + index] *= 3;
        }
        if (Reconstruct(rational) == null) throw new InvalidOperationException("Non-dyadic control rejected");
        double[] corrupt = (double[])source.Clone();
        corrupt[0] += .5;
        if (Reconstruct(corrupt) != null) throw new InvalidOperationException("Corrupted coefficient was accepted");
        for (int leg = 0; leg < 3; leg++)
        {
            double[] missing = (double[])source.Clone();
            for (int term = 0; term < 48; term++) Array.Clear(missing, term * Width + leg * 16, 16);
            if (Complete(missing) == null) throw new InvalidOperationException($"Algebraic completion failed for leg {leg}");
        }
        TestPopulation();
        TestStrategies(source);
        TestExploration(source);
        foreach (int rank in Enumerable.Range(34, 15))
        {
            Options options = new(20261213, 16, 32, [rank], null);
            Batch batch = Initialize(options, 0, rank, source, [], new Progress(), [], options.Walks);
            double[] initial = (double[])batch.Factors.Clone();
            Solve(batch, rank, options.Sweeps);
            for (int lane = 0; lane < options.Walks; lane++)
            {
                Candidate result = Inspect(batch, lane, rank, 0);
                double before = Loss(initial.AsSpan(lane * rank * Width, rank * Width));
                if (!(result.Loss < before) || result.Sweep == 0) throw new InvalidOperationException("No optimization progress");
                if (result.Mask == 0) continue;
                double[] projected = (double[])result.Factors.Clone();
                Pair(projected, result.Mask);
                if (!projected.SequenceEqual(result.Factors)) throw new InvalidOperationException("Broken orbit symmetry");
            }
        }
        SupportControls();
        Console.WriteLine($"CUDA rank tests passed for 34–48 plus temporary ranks 49–50. Refinement, modular constraints, lifting, crossover, transfer, injection, snapshots, staged fractions, promotion scheduling, migration, archive recovery and allocation checks passed. Rank-48 control recovered (loss {restored.Loss:G5}), corruption rejected.");
    }
}
