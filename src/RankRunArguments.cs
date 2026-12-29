internal static partial class RankGpu
{
    // Only solver settings persist in the checkpoint. Run limits, output paths and
    // injections belong to this invocation, including when resuming another run.
    internal sealed record RunArguments(
        Options InitialSettings, string Directory, bool Resume, bool Live, bool Skip47, bool Core,
        int SymmetrySeconds, int Rounds, double Minutes, DateTime? DeadlineUtc, string[] Parents, string[] Injections);

    private static bool ValidRunSettings(Options settings) =>
        settings.Walks is >= 4 and <= 8192 && settings.Sweeps is >= 1 and <= 4096 &&
        settings.Ranks.Length is >= 1 and <= 15 && settings.Ranks.All(rank => rank is >= 34 and <= 48) &&
        settings.Ranks.Distinct().Count() == settings.Ranks.Length && settings.Penalty is >= 0 and <= 1;

    internal static RunArguments ParseRunArguments(string[] args)
    {
        if (args.Length == 0)
            throw new ArgumentException("Missing rank search command", nameof(args));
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
            if (blind && option is "--rank" or "--source" or "--parents" or "--warm-start")
                throw new ArgumentException("The blind benchmark fixes rank 48 and forbids source formulas");
            if (option == "--resume")
            {
                resume = true;
                continue;
            }
            if (option == "--core" && !blind)
            {
                useCore = true;
                continue;
            }
            if (option == "--live" && !blind)
            {
                useLive = true;
                continue;
            }
            if (option == "--skip-47" && !blind)
            {
                skip47 = true;
                continue;
            }
            if (++index >= args.Length)
                throw new ArgumentException($"Missing value for {option}");
            string value = args[index];
            if (option == "--symmetry-seconds" && !blind)
            {
                symmetrySeconds = int.Parse(value);
                if (symmetrySeconds <= 0)
                    throw new ArgumentOutOfRangeException(nameof(symmetrySeconds));
                continue;
            }
            if (option is not ("--minutes" or "--days" or "--until-utc" or "--rounds" or "--output" or "--inject"))
                customized = true;
            switch (option)
            {
                case "--rank":
                    portfolio = value == "portfolio";
                    ranks = portfolio ? PortfolioRanks : ParseRanks(value);
                    break;
                case "--explore" when !blind:
                    explore = value switch { "on" => true, "off" => false, _ => throw new ArgumentException("Use --explore on or off") };
                    break;
                case "--seed":
                    seed = int.Parse(value);
                    break;
                case "--walks":
                    walks = int.Parse(value);
                    break;
                case "--sweeps":
                    sweeps = int.Parse(value);
                    break;
                case "--source":
                    sourcePath = value == "none" ? null : value;
                    break;
                case "--parents":
                    parentPaths.Add(value);
                    break;
                case "--warm-start":
                    warmPaths.Add(value);
                    break;
                case "--inject" when !blind:
                    injections.Add(value);
                    break;
                case "--minutes":
                    minutes = double.Parse(value);
                    break;
                case "--days":
                    minutes = 1440 * double.Parse(value);
                    break;
                case "--until-utc":
                    deadline = DateTimeOffset.Parse(value).UtcDateTime;
                    break;
                case "--penalty":
                    penalty = double.Parse(value);
                    break;
                case "--rounds":
                    rounds = int.Parse(value);
                    break;
                case "--output":
                    directory = value;
                    break;
                default:
                    throw new ArgumentException($"Unknown rank-gpu option {option}");
            }
        }
        if (resume && customized)
            throw new ArgumentException("Resume uses the checkpoint's solver settings");
        if (!resume && injections.Count > 0)
            throw new ArgumentException("--inject requires --resume");
        if (rounds < 1 || !double.IsFinite(minutes) || minutes <= 0 ||
            minutes >= (DateTime.MaxValue - DateTime.UtcNow).TotalMinutes)
            throw new ArgumentOutOfRangeException(nameof(args));
        if (!resume && skip47 && !useLive)
            throw new ArgumentException("--skip-47 requires a live campaign");
        if (useLive && (useCore || symmetrySeconds > 0 || !portfolio || !explore))
            throw new ArgumentException("--live requires an exploratory portfolio without --core or a symmetry trial");
        if (ranks is [48])
            sourcePath = null;
        var settings = new Options(seed, walks, sweeps, ranks, sourcePath, penalty, portfolio, blind, [.. warmPaths], explore);
        if (!ValidRunSettings(settings))
            throw new ArgumentOutOfRangeException(nameof(args));
        return new(settings, Path.GetFullPath(directory), resume, useLive, skip47, useCore, symmetrySeconds,
            rounds, minutes, deadline, [.. parentPaths], [.. injections]);
    }
}
