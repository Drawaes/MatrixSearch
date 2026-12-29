using System.Security.Cryptography;
using System.Text.Json.Serialization;

internal static partial class RankGpu
{
    private static readonly Lazy<byte[]> CoreDirections = new(() =>
    {
        using var stream = SolverTables.Embedded("RankCoreDirections.bin");
        var bits = new byte[3 * 206 * 4];
        stream.ReadExactly(bits);
        if (stream.ReadByte() != -1 || Convert.ToHexString(SHA256.HashData(bits)) != "C95B0EC023B6677D3855D2EFED5F0320A725A61DAF6009875E2383E4A9E0A927")
            throw new InvalidDataException("Core direction catalogue");
        return bits;
    });

    private static int ForbiddenDirections(ReadOnlySpan<int> f)
    {
        var mask = CoreDirections.Value;
        int bad = 0;
        for (int k = 0; k < f.Length; k += 8)
        {
            int n = 0;
            for (int j = k + 7; j >= k; j--)
                n = 3 * n + f[j];
            if (n == 0 || (mask[(k / 8 % 3) * 824 + n / 8] & (1 << (n & 7))) != 0)
                bad++;
        }
        return bad;
    }

    internal sealed record DirectionTrial(long Pairs = 0, long Wins = 0, long Losses = 0, long TrialErrors = 0, long ControlErrors = 0,
        long Samples = 0, long ControlClean = 0, long TrialAdmissible = 0, long ControlAdmissible = 0, long Guarded = 0,
        int TrialBest = 513, int ControlBest = 513, double TrialMs = 0, double ControlMs = 0, SupportStudy? Support = null)
    {
        [JsonIgnore]
        public bool Invalid => Pairs < 0 || Wins < 0 || Losses < 0 || Wins + Losses > Pairs || Samples > Pairs ||
            ControlClean > Samples || TrialAdmissible > Samples || ControlAdmissible > ControlClean || Guarded < Pairs ||
            !double.IsFinite(TrialMs + ControlMs) || TrialMs < 0 || ControlMs < 0 || Support?.Invalid == true;
    }

    // Compare the same random stream in each arm. Only whole-core coordinates
    // use these masks. A rotated chart needs its own pullback of the directions.
    private static double ProjectedCore(ref CoreField field, long visit, float[] seeds, float[] target, float[] scores,
        int sweeps, uint seed, float[] parents, int rotation, bool warm = false, bool guided = false)
    {
        if (field.P != 3)
            return CoreKernel(seeds, target, scores, field.P, sweeps, seed, parents, rotation, warm, guided);
        bool blocks = rotation < 0;
        var s = (blocks ? field.BlockTrial : field.FreeTrial) ?? new DirectionTrial();
        int count = scores.Length;
        bool paired = count >= 64 && count % 2 == 0 && visit % 8 == 0;
        bool useful = s.Samples < 512 || s.TrialAdmissible > s.ControlAdmissible && s.TrialErrors <= 1.12 * s.ControlErrors;
        if (!paired)
        {
            bool guard = useful ? visit % 4 != 3 : visit % 8 == 1;
            double ms = CoreKernel(seeds, target, scores, 3, sweeps, seed, parents, rotation, warm, guided, guard);
            if (guard)
            {
                s = s with { Guarded = s.Guarded + count };
                field = blocks ? field with { BlockTrial = s } : field with { FreeTrial = s };
            }
            return ms;
        }
        int n = count / 2;
        var lane = GC.AllocateUninitializedArray<float>(n * 360);
        var cost = new float[n];
        double Batch(int side)
        {
            double elapsed = CoreKernel(lane, target, cost, 3, sweeps, seed, parents, rotation, warm, guided, side == 1);
            lane.CopyTo(seeds, side * lane.Length);
            cost.CopyTo(scores, side * n);
            return elapsed;
        }
        int first = (int)(visit / 8 % 2);
        double one = Batch(first), two = Batch(1 - first);
        int wins = 0, losses = 0, checkedPairs = 0, clean = 0, admit = 0, control = 0;
        long errors = 0, baseErrors = 0;
        int best = s.TrialBest, baseBest = s.ControlBest;
        for (int i = 0; i < n; i++)
        {
            int x = (int)scores[i + n], y = (int)scores[i];
            wins += x < y ? 1 : 0;
            losses += x > y ? 1 : 0;
            errors += x;
            baseErrors += y;
            best = Math.Min(best, x);
            baseBest = Math.Min(baseBest, y);
            if (i % 128 != visit / 8 % 128 && i != 0)
                continue;
            checkedPairs++;
            for (int side = 0; side < 2; side++)
            {
                int k = 360 * (i + n * side);
                var f = Array.ConvertAll(seeds[k..(k + 360)], v => (int)v);
                if (ForbiddenDirections(f) != 0)
                {
                    if (side == 1)
                        throw new InvalidOperationException("Blocked ternary direction in guarded lane");
                    continue;
                }
                if (side == 0)
                    clean++;
                if (KeepsOriginal(f, 3) || FailedCoreDirection(f) != null)
                    continue;
                if (side == 0)
                    control++;
                else
                    admit++;
            }
        }
        s = s with
        {
            Pairs = s.Pairs + n,
            Wins = s.Wins + wins,
            Losses = s.Losses + losses,
            TrialErrors = s.TrialErrors + errors,
            ControlErrors = s.ControlErrors + baseErrors,
            TrialBest = best,
            ControlBest = baseBest,
            Samples = s.Samples + checkedPairs,
            ControlClean = s.ControlClean + clean,
            TrialAdmissible = s.TrialAdmissible + admit,
            ControlAdmissible = s.ControlAdmissible + control,
            Guarded = s.Guarded + n,
            TrialMs = s.TrialMs + (first == 1 ? one : two),
            ControlMs = s.ControlMs + (first == 0 ? one : two)
        };
        double refinement = RefineSupport(ref s, visit, seeds, target, scores, n, blocks ? -1 - rotation : 0);
        field = blocks ? field with { BlockTrial = s } : field with { FreeTrial = s };
        return one + two + refinement;
    }
}
