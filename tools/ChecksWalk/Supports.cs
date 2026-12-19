using System.Numerics;
using System.Text.Json;

internal static unsafe partial class RankGpu
{
    private sealed partial class LiveWalk
    {
        public static void SupportControl()
        {
            // A disposable positive rank-49 fixture, unrelated to the
            // independent bank. Ascend twice from a verified rank-47 sum.
            var random = new Random(31);
            var terms = RankBinary.Pack(Binary.Value[0]);
            for (int i = 0; i < 2; i++) terms = ApplyAlignment(terms, ChooseAlignment(terms, random, null));
            Verify(RankBinary.Expand(terms), 2, 1);
            var fixture = new LiveWalk();
            int drops = 0;
            var result = fixture.SearchSupports(terms, random, (child, steps) =>
            {
                var replay = terms;
                foreach (var step in steps) replay = ApplySupport(replay, step);
                Require(replay.SequenceEqual(child) && child.Length < 49, "support reduction replay");
                Verify(RankBinary.Expand(child), 2, 1);
                drops++;
            });
            Require(drops > 0 && result.Path.Length >= 2 && result.Terms.Length == 49 &&
                result.Path.Any(step => BitOperations.PopCount(step.Mask) > 2),
                "rank-49 support fixture");
            foreach (var step in result.Path)
            {
                Require(ExactSupports.One(terms, step.Axis, step.Mask), "wrong pair orientation");
                terms = ApplySupport(terms, step);
                Verify(RankBinary.Expand(terms), 2, 1);
            }
            Require(terms.SequenceEqual(result.Terms), "rank-49 chain replay");
            Console.WriteLine($"fixture steps={result.Path.Length} drops={drops} maxWeight=" +
                result.Path.Max(x => BitOperations.PopCount(x.Mask)));

            var state = new LiveWalk();
            for (int i = 0; i < 6; i++)
            {
                var inputs = state.PrepareSquares(2, new Random(11 + i), SquarePlan.For(i), out var starts);
                for (int j = 0; j < starts.Length; j++)
                    Require(ReplaySquare(starts[j]).SequenceEqual(inputs[j]), "support ancestry");
            }
            state = JsonSerializer.Deserialize<LiveWalk>(JsonSerializer.Serialize(state))!;
            foreach (var proof in state.SupportDrops)
            {
                var lower = ReplaySupportPath(proof);
                Require(lower.Length < 49 + proof.Moves.Length, "spurious support drop");
                Verify(RankBinary.Expand(lower), 2, 1);
            }
            var report = state.SupportSearch;
            Require(report.Roots49 == 12 && report.VerifiedStarts > 0 && report.Exchanges > report.VerifiedStarts &&
                report.Drops > 0 && report.CpuMs > 0 && state.SupportDrops.Count is > 0 and <= 16,
                "support accounting");
            Console.WriteLine($"support {JsonSerializer.Serialize(report)}");
        }
    }
}
