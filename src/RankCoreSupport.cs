using System.Runtime.InteropServices;
using System.Text.Json.Serialization;

internal static partial class RankGpu
{
    // The code-to-row map, packed ranks, oriented codes, and orthogonality masks
    // share their layout with native/core_debt.cuh. Use only in fixed coordinates.
    private static readonly Lazy<byte[]> SupportTable = new(ReadSupportTable);
    private static byte[] ReadSupportTable()
    {
        byte[] bytes = SolverTables.ReadBytes("RankCoreSupport.bin", "5E658F0D841E7EFDFB612EE8CF95FEAFBC363A167C9F2FE9D4EBCD634FC90307");
        var table = MemoryMarshal.Cast<byte, int>(bytes);
        if (table.Length != 19684 + 2 * 3 * 4 * 52 + 1689 * 106)
            throw new InvalidDataException("Core support catalogue");
        for (int axis = 0; axis < 3; axis++)
            for (int i = 0; i < 6561; i++)
            {
                bool rejected = i == 0 || (CoreDirections.Value[axis * 824 + i / 8] & (1 << (i % 8))) != 0;
                if (rejected != (table[axis * 6561 + i] < 0))
                    throw new InvalidDataException("Core direction mismatch");
            }
        return bytes;
    }

    [LibraryImport("matrix_core", EntryPoint = "core_refine_support")]
    private static unsafe partial int SupportKernel(float* input, float* target, float* cost, int* stats, int* table,
        int size, int count, int passes, int frozen, int weight, float* milliseconds);

    internal sealed record SupportStudy(long Pairs = 0, long Joint = 0, long BaseJoint = 0, long Taken = 0, long ControlTaken = 0,
        long InitialErrors = 0, long Errors = 0, long BaseErrors = 0, long InitialDebt = 0, long Debt = 0, long BaseDebt = 0,
        long Clear = 0, long BaseClear = 0, int MinDebt = 99999, int MinBaseDebt = 99999, double Ms = 0)
    {
        [JsonIgnore]
        public bool Invalid => Pairs < 0 || Joint > Pairs || BaseJoint > Pairs || Taken + ControlTaken > Pairs ||
            Clear > Pairs || BaseClear > Pairs || MinDebt < 0 || MinBaseDebt < 0 || Ms < 0 || !double.IsFinite(Ms);
    }

    private static unsafe double SupportStep(float[] values, float[] target, float[] cost, int[] report, int freeze, int weight)
    {
        var map = MemoryMarshal.Cast<byte, int>(SupportTable.Value);
        if (values.Length != 360 * cost.Length || target.Length != 512 || report.Length != 2 * cost.Length)
            throw new ArgumentException();
        float time = 0;
        fixed (float* x = values, y = target, z = cost)
        fixed (int* rows = map, details = report)
        {
            int rc = SupportKernel(x, y, z, details, rows, map.Length, cost.Length, 2, freeze, weight, &time);
            if (rc != 0)
                throw new InvalidOperationException("CUDA support update failed " + rc);
        }
        return time;
    }

    // Match on post-sweep guarded starts. Compare full permitted-vector
    // minimization against the same step with one point per missing activation.
    private static double RefineSupport(ref DirectionTrial trial, long visit, float[] seeds, float[] target, float[] costs, int n, int freeze)
    {
        var s = trial.Support ?? new SupportStudy();
        if (s.Pairs >= 8192 && (s.Joint <= s.BaseJoint || s.Errors > 1.03 * s.BaseErrors) && visit % 64 != 0)
            return 0;
        int count = Math.Min(64, n);
        int[] pick = Enumerable.Range(0, count).Select(j => n + (int)((visit / 8 * 67 + j * (n / count)) % n)).ToArray();
        var weighted = new float[count * 360];
        for (int j = 0; j < count; j++)
            Array.Copy(seeds, 360 * pick[j], weighted, j * 360, 360);
        var plain = weighted.ToArray();
        var err = new float[count];
        var baseline = new float[count];
        int[] res = new int[2 * count], control = new int[2 * count];
        double ms = 0;
        for (int k = 0; k < 2; k++)
            ms += ((visit / 8 + k) & 1) == 0 ? SupportStep(plain, target, baseline, control, freeze, 0) :
            SupportStep(weighted, target, err, res, freeze, 1);
        int joint = 0, baseJoint = 0, adopt = 0, ordinary = 0, clear = 0, baseClear = 0;
        int before = 0, after = 0, baseErrors = 0, initialDebt = 0, debt = 0, baseDebt = 0, low = s.MinDebt, baseLow = s.MinBaseDebt;
        for (int j = 0; j < count; j++)
        {
            int lane = pick[j], x = (int)costs[lane], a = (int)err[j], b = (int)baseline[j];
            int d = res[2 * j], da = res[2 * j + 1], db = control[2 * j + 1];
            if (d < 0 || da < 0 || db < 0 || control[2 * j] != d || 16 * a + da > 16 * x + d || b > x)
                throw new InvalidDataException("Support minimization mismatch");
            before += x;
            after += a;
            baseErrors += b;
            initialDebt += d;
            debt += da;
            baseDebt += db;
            low = Math.Min(low, da);
            baseLow = Math.Min(baseLow, db);
            if (da == 0)
                clear++;
            if (db == 0)
                baseClear++;
            if (a < x && da < d)
                joint++;
            if (b < x && db < d)
                baseJoint++;
            if (x == 0)
                continue;
            bool keepA = a == 0 || a <= x && da <= d && (a < x || da < d);
            bool keepB = b == 0 || b <= x && db <= d && (b < x || db < d);
            if (!keepA && !keepB)
                continue;
            bool chooseA = keepA && (!keepB || a < b || a == b && da <= db);
            int score = chooseA ? a : b;
            var winner = chooseA ? weighted : plain;
            if (j == 0 || score == 0)
            {
                var q = Array.ConvertAll(winner[(360 * j)..(360 * j + 360)], v => (int)v);
                if (ForbiddenDirections(q) != 0 || CoreErrors(q, 3) != score ||
                    !seeds.AsSpan(360 * lane, 24 * freeze).SequenceEqual(winner.AsSpan(360 * j, 24 * freeze)))
                    throw new InvalidDataException("Bad support candidate");
            }
            if (chooseA)
                adopt++;
            else
                ordinary++;
            Array.Copy(winner, 360 * j, seeds, 360 * lane, 360);
            costs[lane] = score;
        }
        trial = trial with
        {
            Support = s with
            {
                Pairs = s.Pairs + count,
                Joint = s.Joint + joint,
                BaseJoint = s.BaseJoint + baseJoint,
                Taken = s.Taken + adopt,
                ControlTaken = s.ControlTaken + ordinary,
                InitialErrors = s.InitialErrors + before,
                Errors = s.Errors + after,
                BaseErrors = s.BaseErrors + baseErrors,
                InitialDebt = s.InitialDebt + initialDebt,
                Debt = s.Debt + debt,
                BaseDebt = s.BaseDebt + baseDebt,
                MinDebt = low,
                MinBaseDebt = baseLow,
                Clear = s.Clear + clear,
                BaseClear = s.BaseClear + baseClear,
                Ms = s.Ms + ms
            }
        };
        return ms;
    }
}
