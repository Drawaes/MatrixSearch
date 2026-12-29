using System.Text.Json;

internal static class Report
{
    private static JsonElement Read(string path)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone();
    }

    internal static void Run()
    {
        JsonElement certificates = Read("results/best-certificates.json");
        JsonElement baseline = Read("results/baselines.json").GetProperty("baselines")[1];
        List<object> families = [];
        foreach (JsonElement certificate in certificates.EnumerateArray())
        {
            long digits = certificate.GetProperty("decimal_digits_rStar").GetInt64();
            families.Add(new
            {
                spec = certificate.GetProperty("spec"),
                phi = certificate.GetProperty("Phi"),
                digitsRStar = digits,
                digitsMStar = certificate.GetProperty("decimal_digits_mStar").GetInt64(),
                digitsA = certificate.GetProperty("decimal_digits_A").GetInt64(),
                digitsB = certificate.GetProperty("decimal_digits_B").GetInt64(),
                seedSize = certificate.TryGetProperty("seed_side_bound", out JsonElement bound) ? (JsonElement?)bound : null,
                reductionInLogRPercentVersusProvided226Fixture = certificate.GetProperty("target").GetString() == "2.26" ? 100.0 * (baseline.GetProperty("decimal_digits_rStar").GetInt64() - digits) / baseline.GetProperty("decimal_digits_rStar").GetInt64() : (double?)null
            });
        }
        List<object> multiplication = [];
        JsonElement[] rows = Read("results/multiply-benchmarks.json").EnumerateArray().ToArray();
        foreach (var group in rows.GroupBy(row => (Side: row.GetProperty("side").GetInt32(), Pattern: row.GetProperty("pattern").GetString())))
        {
            foreach (var comparison in new[] { (Name: "input-scaled-strict", Tolerance: 1e-6, Relative: (double?)null), (Name: "input-scaled-relaxed", Tolerance: 1e-4, Relative: (double?)null), (Name: "output-relative", Tolerance: 1e-6, Relative: (double?)1e-5) })
            {
                double tolerance = comparison.Tolerance;
                JsonElement[] eligible = group.Where(row => row.GetProperty("inputScaledError").GetDouble() <= tolerance && (comparison.Relative == null || row.GetProperty("relativeFrobeniusError").GetDouble() <= comparison.Relative)).ToArray();
                JsonElement resident = eligible.MinBy(row => row.GetProperty("residentMedianMs").GetDouble());
                JsonElement host = eligible.MinBy(row => row.GetProperty("hostMedianMs").GetDouble());
                multiplication.Add(new
                {
                    group.Key.Side,
                    group.Key.Pattern,
                    comparison = comparison.Name,
                    tolerance,
                    relativeFrobeniusTolerance = comparison.Relative,
                    residentWinner = resident.GetProperty("name").GetString(),
                    residentMedianMs = resident.GetProperty("residentMedianMs").GetDouble(),
                    residentP95Ms = resident.GetProperty("residentP95Ms").GetDouble(),
                    hostWinner = host.GetProperty("name").GetString(),
                    hostMedianMs = host.GetProperty("hostMedianMs").GetDouble(),
                    hostP95Ms = host.GetProperty("hostP95Ms").GetDouble(),
                    residentWinnerInputScaledError = resident.GetProperty("inputScaledError").GetDouble(),
                    residentWinnerRelativeFrobeniusError = resident.GetProperty("relativeFrobeniusError").GetDouble()
                });
            }
        }
        JsonElement state = Read("results/family-checkpoint.json"), flips = Read("results/flip-checkpoint.json");
        JsonElement coverage = Read("results/coverage.json");
        JsonElement[] flipEvents = Directory.EnumerateFiles("results", "flip-improvement-*.json").Concat(Directory.EnumerateFiles("results", "flip-schedule-improvement-*.json")).Select(Read).ToArray();
        double? firstFlip = flipEvents.Length == 0 ? null : flipEvents.Min(row => row.GetProperty("elapsedSeconds").GetDouble());
        double? bestFlip = flipEvents.Length == 0 ? null : flipEvents.Max(row => row.GetProperty("elapsedSeconds").GetDouble());
        object[] dispatch = Read("results/score-dispatch.json").EnumerateArray().Select(row => (object)new
        {
            count = row.GetProperty("count").GetInt32(),
            cpuMedianMs = Benchmarks.Percentile(row.GetProperty("cpuMs").EnumerateArray().Select(value => value.GetDouble()).ToArray(), .5),
            pageableGpuMedianMs = Benchmarks.Percentile(row.GetProperty("pageableMs").EnumerateArray().Select(value => value.GetDouble()).ToArray(), .5),
            pinnedGpuMedianMs = Benchmarks.Percentile(row.GetProperty("pinnedMs").EnumerateArray().Select(value => value.GetDouble()).ToArray(), .5)
        }).ToArray();
        List<object> verifiedFrontier = [];
        List<JsonElement> archived = certificates.EnumerateArray().ToList();
        foreach (string path in Directory.EnumerateFiles("results/certificates", "*.json"))
            archived.AddRange(Read(path).EnumerateArray());
        foreach (var group in archived.GroupBy(row => row.GetProperty("target").GetString()))
        {
            JsonElement[] distinct = group.DistinctBy(row => row.GetProperty("spec").GetRawText()).ToArray();
            foreach (JsonElement candidate in distinct)
            {
                decimal phi = decimal.Parse(candidate.GetProperty("Phi").GetProperty("upper").GetString()!);
                long rankDigits = candidate.GetProperty("decimal_digits_rStar").GetInt64(), copiesDigits = candidate.GetProperty("decimal_digits_mStar").GetInt64();
                bool dominated = distinct.Any(other => other.GetProperty("decimal_digits_rStar").GetInt64() <= rankDigits && other.GetProperty("decimal_digits_mStar").GetInt64() <= copiesDigits &&
                    decimal.Parse(other.GetProperty("Phi").GetProperty("upper").GetString()!) <= phi &&
                    (other.GetProperty("decimal_digits_rStar").GetInt64() < rankDigits || other.GetProperty("decimal_digits_mStar").GetInt64() < copiesDigits || decimal.Parse(other.GetProperty("Phi").GetProperty("upper").GetString()!) < phi));
                if (!dominated)
                    verifiedFrontier.Add(candidate);
            }
        }
        Program.Save("results/verified-frontier.json",
            new
            {
                scope = "independently certified checkpoint winners; compared by decimal digit counts and outward Phi upper bounds",
                points = verifiedFrontier
            });
        Program.Save("results/summary.json", new
        {
            families,
            multiplication,
            familyIterations = state.GetProperty("Iterations"),
            familyActiveSeconds = state.GetProperty("ElapsedSeconds"),
            familyScreenedImprovements = state.GetProperty("Accepted"),
            familyRecordedGpuMilliseconds = state.GetProperty("GpuMilliseconds"),
            familyGpuMeasurementBeginsAtIteration = state.GetProperty("GpuMeasuredSinceIteration"),
            flipWalks = flips.GetProperty("Walks"),
            flipProposals = flips.GetProperty("Steps"),
            flipLegalMoves = flips.GetProperty("LegalMoves"),
            flipVerifiedImprovements = flips.GetProperty("VerifiedImprovements"),
            flipSeconds = flips.GetProperty("Seconds"),
            flipScheduleImprovements = flips.TryGetProperty("ScheduleImprovements", out JsonElement scheduleCount) ? scheduleCount.GetInt32() : 0,
            flipVerifiedImprovementsPerReservedGpuHour = flips.GetProperty("VerifiedImprovements").GetInt32() * 3600.0 / flips.GetProperty("Seconds").GetDouble(),
            flipTotalVerifiedImprovementsPerReservedGpuHour = (flips.GetProperty("VerifiedImprovements").GetInt32() + (flips.TryGetProperty("ScheduleImprovements", out JsonElement schedules) ? schedules.GetInt32() : 0)) * 3600.0 / flips.GetProperty("Seconds").GetDouble(),
            flipFirstVerifiedImprovementSeconds = firstFlip,
            flipLastVerifiedImprovementSeconds = bestFlip,
            initialGridSettingsRemovedBeforeScoringPercent = 100.0 * (1.0 - coverage.GetProperty("scores").GetDouble() / coverage.GetProperty("rawSettings").GetDouble()),
            familyCertificationSecondsWithRecordedInstrumentation = state.GetProperty("CertificationSeconds"),
            scoreDispatch = dispatch,
            scope = "Finite standard shifted-chain supply; heuristic exploration, independently certified winners. Multiplication winners are lowest observed medians on this device and these inputs. No global optimality or strict O(n^2.25) claim."
        });
        Console.WriteLine(JsonSerializer.Serialize(new { families, multiplication = multiplication.Where((_, index) => index % 8 == 0) }, Program.Json));
    }
}
