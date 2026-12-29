using System.Globalization;
using System.Text.Json;

internal static partial class Program
{
    private const string Help = """
        Usage
          dotnet bin/MatrixSearch.dll <command> [options]

        Run 'rank-gpu --help' for search and resume options. With no arguments
        MatrixSearch runs 'test'. Run from the repository root to use the fixtures.

        Search and replay
          rank-gpu          rank-gpu-blind      rank-campaign       rank-discovery
          rank-polish       rank-analytic       rank-screen-audit   rank-singular-audit
          orbit-search      dyadic-search       dyadic-gpu          dyadic-gpu-replay
          flips             cpu-flips           replay-flip         structural
          search            formulas            verify              report
          recurrence        order-dp            generate            dyadic-reachability

        Tests and benchmarks
          test              rank-gpu-test       rank-orbit-test     rank-structural-test
          dyadic-test       dyadic-gpu-test     dyadic-gpu-recovery structural-test
          generated-test    benchmark           scorebench          orderbench
          rank-space-bench  rank-repair-bench   rank-group-bench    rank-discovery-bench
          orbit-benchmark   dyadic-gpu-bench    flip-parallel-bench

        See docs/running.md for examples and hardware requirements.
        """;

    private const string RankHelp = """
        Usage
          dotnet bin/MatrixSearch.dll rank-gpu [options]

        Start a search
          --rank <ranks>          Choose a portfolio, a list (46,45) or a range (40-46).
          --explore <on|off>      Enable or disable exploratory search.
          --live                  Run the live search engines.
          --skip-47               Focus a live run on ranks 40 through 46.
          --core                  Run the core portfolio search.
          --source <path|none>    Set or omit the source formula.
          --parents <path>        Import parent formulas.
          --warm-start <path>     Import starting candidates.

        On resume, --inject <path> imports additional candidates.
        """;

    private const string BlindHelp = """
        Usage
          dotnet bin/MatrixSearch.dll rank-gpu-blind [options]

        The blind benchmark searches rank 48 from random starts without a source formula.
        """;

    private const string RunOptions = """

        Run limits and output
          --output <directory>    Use an empty directory for a new run.
          --minutes <number>      Set the time budget in minutes (default 15).
          --days <number>         Set the time budget in days.
          --until-utc <time>      Set a UTC deadline.
          --rounds <count>        Limit the number of rounds.

        Resume a search
          --resume                Read settings and state from the output directory.

        A new search also accepts --seed, --walks, --sweeps and --penalty.
        See docs/rank-search.md for the full search configuration.
        """;

    private static int Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (args is ["help" or "--help" or "-h"])
        {
            Console.WriteLine(Help);
            return 0;
        }
        if (args is ["rank-gpu" or "rank-gpu-blind", "--help" or "-h"])
        {
            Console.WriteLine(args[0] == "rank-gpu-blind" ? BlindHelp : RankHelp);
            Console.WriteLine(RunOptions);
            return 0;
        }

        try
        {
            var run = ResolveCommand(args.Length == 0 ? "test" : args[0]);
            Directory.CreateDirectory("results");
            run(args);
            return 0;
        }
        catch (ArgumentException e)
        {
            Console.Error.WriteLine(e.Message);
            return 1;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine(e);
            return 1;
        }
    }

    private static Action<string[]> ResolveCommand(string command) => command switch
    {
        "rank-gpu" or "rank-gpu-blind" => RankGpu.Run,
        "rank-campaign" => RankCampaign.Run,
        "rank-discovery" => RankGpu.Discovery,
        "rank-polish" => RankGpu.DiscoveryPolish,
        "rank-analytic" => RankGpu.Analytic,
        "rank-screen-audit" => static args => RankGpu.ReplayRestrictions(RequiredPath(args)),
        "rank-singular-audit" => static args => RankGpu.SingularAudit(args[1..]),
        "orbit-search" => OrbitSearch.Run,
        "dyadic-search" => DyadicSearch.Run,
        "dyadic-gpu" => DyadicGpuSearch.Run,
        "dyadic-gpu-replay" => static args => DyadicGpu.ReplayWitness(RequiredPath(args)),
        "flips" => FlipSearch.Run,
        "cpu-flips" => static _ => CpuFlips.Run(),
        "replay-flip" => static args => FlipSearch.Replay(RequiredPath(args)),
        "structural" => StructuralSearch.Run,
        "search" => Search,
        "formulas" => Formulas.Run,
        "verify" => static args => Verify(RequiredPath(args), args.Length > 2 ? args[2] : "results/verified.json"),
        "report" => static _ => Report.Run(),
        "recurrence" => static _ => Recurrence.Test(),
        "order-dp" => static _ => OrderOptimizer.Test(),
        "generate" => static _ => Generate(),
        "dyadic-reachability" => static _ => DyadicReachability.Run(),

        "test" => static _ => Test(),
        "rank-gpu-test" => RankGpu.Test,
        "rank-orbit-test" => static _ => RankGpu.OrbitTests(),
        "rank-structural-test" => static _ => RankGpu.TestStructural(),
        "dyadic-test" => static _ => DyadicReachability.Test(),
        "dyadic-gpu-test" => static _ => DyadicGpu.Test(),
        "dyadic-gpu-recovery" => static _ => DyadicGpu.RecoveryBenchmark(),
        "structural-test" => static _ => StructuralSearch.Test(),
        "generated-test" => static _ => GeneratedTest(),
        "benchmark" => Benchmarks.Run,
        "scorebench" => static _ => ScoreBench(),
        "orderbench" => static _ => OrderBench.Execute(),
        "rank-space-bench" => static _ => RankGpu.SpaceBenchmark(),
        "rank-repair-bench" => RankGpu.RepairBenchmark,
        "rank-group-bench" => RankGpu.GroupBenchmark,
        "rank-discovery-bench" => RankGpu.DiscoveryBench,
        "orbit-benchmark" => Benchmarks.RunOrbit,
        "dyadic-gpu-bench" => static _ => DyadicGpu.Benchmark(),
        "flip-parallel-bench" => static _ => FlipParallelBench.Run(),
        _ => throw new ArgumentException($"Unknown command '{command}'. Use --help to list commands.")
    };

    private static string RequiredPath(string[] args) => args.Length > 1
        ? args[1]
        : throw new ArgumentException($"Usage: {args[0]} <path>");

    private static void Generate()
    {
        using var input = File.OpenRead("results/schedule-winners.json");
        foreach (Scheme scheme in JsonSerializer.Deserialize<Scheme[]>(input)!)
            Formulas.Generate(scheme, $"src/GeneratedSide{scheme.Side}.cs", $"GeneratedSide{scheme.Side}");
    }
}
