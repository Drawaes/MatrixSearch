using System.Text.Json.Nodes;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveState
    {
        public static void PromotionControl()
        {
            // Test the same publication, migration and resume paths with the
            // known ordinary rank-48 control in a private directory.
            var folder = Directory.CreateTempSubdirectory("rank-promotion-");
            try
            {
                using var state = new LiveState { directory = folder.FullName };
                var json = JsonNode.Parse(File.ReadAllBytes(DefaultSource))!;
                var terms = json["Terms"]!;
                foreach (var (term, scale) in new[] { (0, 25), (1, 27), (2, 65537) })
                foreach (string leg in new[] { "U", "V" })
                {
                    var values = terms[term]![leg]!.AsArray();
                    for (int i = 0; i < 16; i++)
                    {
                        var parts = values[i]!.GetValue<string>().Split('/');
                        int n = int.Parse(parts[0]), d = parts.Length == 1 ? 1 : int.Parse(parts[1]);
                        values[i] = leg == "U" ? $"{n}/{d * scale}" : $"{n * scale}/{d}";
                    }
                }
                state.recoverJobs[0] = Task.FromResult<string?>(json.ToJsonString());
                state.CollectResearch(0, true);
                CheckPipeline(state.Certificates["rational"] == 48, "research publication");
                Candidate[][] groups = PortfolioRanks.Select(_ => Array.Empty<Candidate>()).ToArray();
                var progress = PortfolioRanks.Select(_ => new Progress()).ToArray();
                double[]? seed = null;
                int? solved = null;
                state.PromoteResearch(1, groups, progress, ref solved, ref seed);
                CheckPipeline(solved == null, "rank 48 counted as a new discovery");
                solved = 49; // make the known formula an improvement for this control
                state.PromoteResearch(1, groups, progress, ref solved, ref seed);
                CheckPipeline(solved == 48 && seed != null && progress[0].PendingWave?.Seed.Rank == 47,
                    "missing promotion or numerical parent");
                state.PromoteResearch(2, groups, progress, ref solved, ref seed);
                string root = Path.Combine(folder.FullName, "improvement-48.json");
                CheckPipeline(File.ReadAllBytes(root).SequenceEqual(File.ReadAllBytes(ResearchPath(folder.FullName, 48))),
                    "rational proof changed during import");
                File.Delete(root);
                var migrated = RestoreIdentity(folder.FullName, null, 48)!;
                var restored = RestoreIdentity(folder.FullName, 48, 48)!;
                CheckPipeline(restored.SequenceEqual(seed!) && migrated.SequenceEqual(restored) &&
                    Loss(restored) < 1e-12, "rational rank resume");
                terms[0]!["U"]![0] = "1/1000000000000000000000000000007";
                File.WriteAllText(root, json.ToJsonString());
                try { RestoreIdentity(folder.FullName, 48, 48); }
                catch (InvalidDataException) { return; }
                throw new InvalidOperationException("corrupt off-grid identity accepted");
            }
            finally { folder.Delete(true); }
        }
    }
}
