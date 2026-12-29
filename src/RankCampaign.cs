using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

internal static class RankCampaign
{
    private sealed record State(DateTime DeadlineUtc, string Phase, int Attempts = 0, int Failures = 0,
        int? Worker = null, int? LastExitCode = null, bool Live = false);

    // Registration is opt-in, scoped to the interactive user and this campaign.
    // Paths travel as environment data and never become PowerShell source.
    private static void RegisterRecovery(string directory, DateTime deadline)
    {
        if (!OperatingSystem.IsWindows())
            throw new PlatformNotSupportedException("Logon recovery requires Windows");
        const string script = """
            $ErrorActionPreference = 'Stop'
            $user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
            $action = New-ScheduledTaskAction -Execute $env:MM_EXECUTABLE -WorkingDirectory $env:MM_DIRECTORY -Argument $env:MM_ARGUMENTS
            $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
            $trigger.EndBoundary = $env:MM_END
            $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
            $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -DeleteExpiredTaskAfter (New-TimeSpan -Hours 1)
            Register-ScheduledTask -TaskName $env:MM_TASK -Trigger $trigger -Action $action -Principal $principal -Settings $settings | Out-Null
            """;
        string name = "MatrixSearch-" + Guid.NewGuid().ToString("N");
        string executable = Environment.ProcessPath!;
        string assembly = Path.GetFileNameWithoutExtension(executable).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
            ? $"\"{typeof(RankCampaign).Assembly.Location}\" " : "";
        ProcessStartInfo setup = new(Path.Combine(Environment.SystemDirectory, "WindowsPowerShell", "v1.0", "powershell.exe"))
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            ArgumentList = { "-NoProfile", "-NonInteractive", "-Command", script }
        };
        setup.Environment["MM_TASK"] = name;
        setup.Environment["MM_EXECUTABLE"] = executable;
        setup.Environment["MM_DIRECTORY"] = Environment.CurrentDirectory;
        setup.Environment["MM_ARGUMENTS"] = $"{assembly}rank-campaign --recover --campaign-ticks {deadline.Ticks} --output \"{Path.TrimEndingDirectorySeparator(directory)}\"";
        setup.Environment["MM_END"] = deadline.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture);
        using var process = Process.Start(setup)!;
        process.WaitForExit();
        if (process.ExitCode != 0)
            throw new InvalidOperationException("Could not register Windows logon recovery");
        Console.WriteLine($"Registered logon recovery task {name}");
    }

    internal static void Run(string[] args)
    {
        bool resume = false, recover = false, logon = false, keepDeadline = false;
        long? expected = null;
        string? directory = null;
        double? minutes = null;
        int symmetrySeconds = 0;
        bool useCore = false, live = false;
        for (int i = 1; i < args.Length; i++)
        {
            string option = args[i];
            if (option == "--resume")
            {
                resume = true;
                continue;
            }
            if (option == "--core")
            {
                useCore = true;
                continue;
            }
            if (option == "--live")
            {
                live = true;
                continue;
            }
            if (option == "--keep-deadline")
            {
                keepDeadline = true;
                continue;
            }
            if (option == "--on-logon")
            {
                logon = true;
                continue;
            }
            if (option == "--recover")
            {
                recover = true;
                continue;
            }
            if (++i == args.Length)
                throw new ArgumentException($"Missing value for {option}");
            if (option == "--output")
                directory = Path.GetFullPath(args[i]);
            else if (option == "--symmetry-seconds")
                symmetrySeconds = int.Parse(args[i], CultureInfo.InvariantCulture);
            else if (option == "--campaign-ticks")
                expected = long.Parse(args[i], CultureInfo.InvariantCulture);
            else if (option is "--minutes" or "--days" && minutes == null)
                minutes = double.Parse(args[i], CultureInfo.InvariantCulture) * (option == "--days" ? 1440 : 1);
            else
                throw new ArgumentException($"Unexpected campaign option {option}");
        }
        if (symmetrySeconds < 0 || directory == null || recover && (resume || minutes.HasValue || logon || keepDeadline || symmetrySeconds != 0) ||
            keepDeadline && (!resume || minutes.HasValue || logon) ||
            !recover && (expected != null || !keepDeadline && !(minutes > 0 && double.IsFinite(minutes.Value))))
            throw new ArgumentException("Specify a duration, --resume --keep-deadline or --recover with --output DIR");
        string checkpoint = Path.Combine(directory, "checkpoint.json");
        string manifest = Path.Combine(directory, "campaign.json"), stop = Path.Combine(directory, "stop");
        if (recover && !File.Exists(manifest))
            throw new FileNotFoundException("No campaign to recover", manifest);
        if (!recover && File.Exists(stop))
            throw new InvalidOperationException("Remove the stop file before starting a new campaign");
        DateTime deadline = recover || keepDeadline ? default : DateTime.UtcNow.AddMinutes(minutes!.Value);
        if (!resume && !recover)
        {
            Directory.CreateDirectory(directory);
            RankGpu.SeedCampaign(directory);
        }
        if (!File.Exists(checkpoint) && !File.Exists(Path.ChangeExtension(checkpoint, "previous.json")))
            throw new FileNotFoundException("Missing search checkpoint", checkpoint);

        using FileStream supervisor = new(Path.Combine(directory, "campaign.lock"), FileMode.OpenOrCreate,
            FileAccess.Write, FileShare.None);
        State? prior = File.Exists(manifest) ? JsonSerializer.Deserialize<State>(File.ReadAllText(manifest)) : null;
        if (!recover && prior?.Phase == "running" && prior.DeadlineUtc > DateTime.UtcNow)
            throw new InvalidOperationException("A campaign is pending. Use --recover to keep its deadline.");
        State state = recover ? prior ?? throw new InvalidDataException("Missing campaign state") :
            new(deadline, "running", Live: live || resume && prior?.Live == true);
        if (keepDeadline)
        {
            if (prior is not { Phase: "stopped" or "failed", Worker: null } || prior.DeadlineUtc <= DateTime.UtcNow)
                throw new InvalidOperationException("The campaign must be stopped or failed with time remaining");
            state = prior with { Phase = "running", Worker = null, Failures = 0 };
        }
        if (live)
            state = state with { Live = true };
        if (state.Live && (useCore || symmetrySeconds > 0))
            throw new ArgumentException("Live scheduling requires its own portfolio");
        if (expected.HasValue && state.DeadlineUtc.Ticks != expected.Value)
            return;
        if (state.Phase != "running")
        {
            Console.WriteLine($"Campaign {state.Phase}");
            return;
        }
        string runLock = Path.Combine(directory, "run.lock");
        bool WorkerActive()
        {
            try
            {
                using FileStream probe = new(runLock, FileMode.OpenOrCreate, FileAccess.Write, FileShare.None);
                return false;
            }
            catch (IOException error) when ((error.HResult & 0xffff) is 32 or 33) { return true; }
        }
        if (!recover && WorkerActive())
            throw new InvalidOperationException("Search is already running");
        void Save(State next)
        {
            state = next;
            Program.Save(manifest, state);
        }
        ConsoleCancelEventHandler cancel = (_, e) =>
        {
            e.Cancel = true;
            File.WriteAllText(stop, "User requested stop");
        };
        Console.CancelKeyPress += cancel;
        try
        {
            if (logon)
                RegisterRecovery(directory, state.DeadlineUtc);
            Save(state);
            while (true)
            {
                // An orphaned worker may still own the search after the supervisor exits.
                while (WorkerActive())
                    Thread.Sleep(1000);
                if (recover && state.Worker.HasValue && File.Exists(Path.Combine(directory, "status.json")))
                {
                    using var orphan = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "status.json")));
                    var last = orphan.RootElement;
                    if (last.GetProperty("pid").GetInt32() == state.Worker &&
                        last.GetProperty("phase").GetString() is "completed" or "verified" or "stopped")
                    {
                        Save(state with { Phase = last.GetProperty("phase").GetString()!, Worker = null, LastExitCode = 0 });
                        return;
                    }
                }
                if (File.Exists(stop) || DateTime.UtcNow >= state.DeadlineUtc)
                {
                    Save(state with { Phase = File.Exists(stop) ? "stopped" : "completed", Worker = null });
                    return;
                }

                ProcessStartInfo start = new(Environment.ProcessPath!)
                {
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                if (Path.GetFileNameWithoutExtension(start.FileName).Equals("dotnet", StringComparison.OrdinalIgnoreCase))
                    start.ArgumentList.Add(typeof(RankCampaign).Assembly.Location);
                foreach (string arg in new[] { "rank-gpu", "--resume", "--output", directory, "--until-utc",
                    state.DeadlineUtc.ToString("O", CultureInfo.InvariantCulture) })
                    start.ArgumentList.Add(arg);
                if (useCore)
                    start.ArgumentList.Add("--core");
                if (state.Live)
                    start.ArgumentList.Add("--live");
                // A failed worker must not restart the experiment indefinitely.
                if (symmetrySeconds > 0)
                {
                    start.ArgumentList.Add("--symmetry-seconds");
                    start.ArgumentList.Add(symmetrySeconds.ToString(CultureInfo.InvariantCulture));
                    symmetrySeconds = 0;
                }
                using Process child = new() { StartInfo = start };
                child.OutputDataReceived += (_, line) => { if (line.Data != null) Console.WriteLine(line.Data); };
                child.ErrorDataReceived += (_, line) => { if (line.Data != null) Console.Error.WriteLine(line.Data); };
                Stopwatch elapsed = Stopwatch.StartNew();
                child.Start();
                child.BeginOutputReadLine();
                child.BeginErrorReadLine();
                Save(state with { Worker = child.Id, Attempts = state.Attempts + 1 });
                child.WaitForExit();
                if (child.ExitCode == 0)
                {
                    using var status = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "status.json")));
                    string phase = status.RootElement.GetProperty("phase").GetString()!;
                    if (phase is not ("completed" or "verified" or "stopped"))
                        throw new InvalidDataException($"Unexpected worker completion phase {phase}");
                    Save(state with { Phase = phase, Worker = null, LastExitCode = 0 });
                    return;
                }
                int failures = elapsed.Elapsed.TotalMinutes >= 5 ? 1 : state.Failures + 1;
                Save(state with
                {
                    Worker = null,
                    LastExitCode = child.ExitCode,
                    Failures = failures,
                    Phase = failures >= 4 ? "failed" : "running"
                });
                if (failures >= 4)
                    throw new InvalidOperationException("Four consecutive worker failures. Check the search log.");
                for (int tick = 0; tick < (10 << failures) && !File.Exists(stop) && DateTime.UtcNow < state.DeadlineUtc; tick++)
                    Thread.Sleep(100);
            }
        }
        finally { Console.CancelKeyPress -= cancel; }
    }
}
