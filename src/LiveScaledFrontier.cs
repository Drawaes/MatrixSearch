internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // Extra supports are constraints, not certificates on Root. They
        // were certified on a different representative of this digit.
        public sealed record Repair(Obstruction Root, int Axis, int Seed, int Round, int[][] Extra);
        private const int MaxRounds = 4, MaxConstraints = 64;

        internal static int SelectAxis(Lane lane)
        {
            long trials = lane.AxisAttempts.Sum();
            // Rotate until a strategy actually lifts q to 2q. Reserve
            // every fourth trial for exploration after that.
            if (trials % 4 == 3 || lane.AxisLifts.Sum() == 0)
                return (int)(trials % 3);
            int best = 0;
            for (int i = 1; i < 3; i++)
                if (lane.AxisLifts[i] / (1.0 + lane.AxisAttempts[i]) >
                   lane.AxisLifts[best] / (1.0 + lane.AxisAttempts[best]))
                    best = i;
            return best;
        }

        private static void ValidatePlan(Node node, Repair plan, int q, int[] residual)
        {
            if (!node.Retry || node.Modulus != q || plan.Root.Modulus != q ||
                plan.Root.Data.Length != node.X.Length || (uint)plan.Axis >= 3 ||
                (uint)plan.Round >= MaxRounds || plan.Extra.Length < plan.Round ||
                plan.Extra.Length + 1 + plan.Root.Additional.Length != node.Certificates ||
                node.Certificates > MaxConstraints || !VerifyObstruction(plan.Root, q) ||
                plan.Extra.Any(rows => rows.Length is 0 or > 4096 || rows.Any(h => (uint)h >= 4096)) ||
                !ClearsAll(residual, plan.Root, plan.Extra))
                throw new InvalidDataException("Invalid scaled repair checkpoint");
        }

        private static void RepairFrontier(Lane lane, Node node, Obstruction failure, int q,
            int seed, int[]? lower, bool complete)
        {
            var plan = node.Plan;
            if (plan != null)
            {
                if (plan.Round + 1 >= MaxRounds || node.Certificates >= MaxConstraints)
                {
                    lane.FeedbackLimit++;
                    return;
                }
                // All prior constraints vanished on this child. Every
                // newly verified conflict therefore adds a distinct row.
                var added = failure.Supports.Take(MaxConstraints - node.Certificates).ToArray();
                plan = plan with { Round = plan.Round + 1, Extra = [.. plan.Extra, .. added] };
                lane.FeedbackRounds++;
                lane.FeedbackRows += added.Length;
                // The child's mod-four solution belongs to its Jacobian.
                lower = null;
                complete = false;
            }
            else if (!complete)
            {
                int axis = SelectAxis(lane);
                lane.AxisAttempts[axis]++;
                plan = new(failure, axis, seed, 0, []);
            }
            var root = plan?.Root ?? failure;
            int count = 1 + root.Additional.Length + (plan?.Extra.Length ?? 0);
            var rng = new Random(plan?.Seed ?? seed);
            var child = ChangeDigit(root, q, rng, lower: lower, complete: complete,
                requireEarlier: q >= 8 && !complete, firstAxis: plan?.Axis ?? -1, extra: plan?.Extra);
            if (child == null)
                return;
            if (complete)
                lane.CompleteRepairs++;
            if (count > 1)
                lane.MultiCleared++;
            Enqueue(lane, child, q, q, true, count, plan);
        }
    }
}
