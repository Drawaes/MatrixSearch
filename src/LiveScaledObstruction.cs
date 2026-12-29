using System.Numerics;

internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // Rows is the support of a binary left-null vector w. Data contains
        // the specific factors at the failed digit, not a hash of the parent.
        public sealed record Obstruction(int Modulus, byte[] Data, int[] Rows)
        {
            // All supports refer to this same parent and modulus. A legacy
            // checkpoint with just Rows is a valid singleton.
            public int[][] Additional { get; init; } = [];
            internal IEnumerable<int[]> Supports => Additional.Prepend(Rows);
        }

        private static int[] Contract(int[] x, int[] rows)
        {
            var g = new int[x.Length];
            foreach (int h in rows)
            {
                for (int t = 0; t < x.Length; t += 48)
                {
                    int a = t + h / 256, b = t + 16 + h / 16 % 16, c = t + 32 + h % 16;
                    g[a] += x[b] * x[c];
                    g[b] += x[a] * x[c];
                    g[c] += x[a] * x[b];
                }
            }
            return g;
        }

        private static bool Compatible(int[] x, int[] residual, int m, int[] rows)
        {
            if (rows.Length is 0 or > 4096)
                return false;
            int last = -1, right = 0;
            foreach (int h in rows)
            {
                if (h <= last || h >= 4096)
                    return false;
                right ^= residual[h];
                last = h;
            }
            return right == m && Contract(x, rows).All(v => (v & 1) == 0);
        }

        // Replay the full bundle independently of elimination. Both J^T w
        // and w^T(qT-F)/m must be checked again after changing the parent.
        internal static bool VerifyObstruction(Obstruction failure, int q)
        {
            int m = failure.Modulus;
            if (m < 2 || m >= MaxModulus || !BitOperations.IsPow2(m) ||
                failure.Data.Length is 0 or > 3072 || failure.Data.Length % 48 != 0 ||
                failure.Additional.Length >= WitnessLimit)
                return false;
            var x = Array.ConvertAll(failure.Data, b => (int)b);
            if (!HasProducts(x) || x.Any(v => v >= 2 * Math.Max(q, m)))
                return false;
            var r = Residual(x, q, 2 * m);
            if (r.Any(v => (v & (m - 1)) != 0))
                return false;
            List<int[]> seen = [];
            foreach (var rows in failure.Supports)
            {
                if (seen.Any(a => a.AsSpan().SequenceEqual(rows)) || !Compatible(x, r, m, rows))
                    return false;
                seen.Add(rows);
            }
            return true;
        }

        internal static Obstruction Combine(Obstruction current, int q, IReadOnlyList<Obstruction> previous)
        {
            if (current.Additional.Length + 1 >= WitnessLimit || previous.Count == 0)
                return current;
            var supports = current.Supports.ToList();
            int[] x = Array.ConvertAll(current.Data, b => (int)b);
            int[] residual = Residual(x, q, 2 * current.Modulus);
            int entries = supports.Sum(a => a.Length);
            for (int i = previous.Count - 1; i >= 0 && supports.Count < WitnessLimit; i--)
            {
                var old = previous[i];
                if (old.Modulus != current.Modulus || old.Data.Length != x.Length)
                    continue;
                foreach (var rows in old.Supports)
                {
                    if (supports.Count == WitnessLimit)
                        break;
                    if (entries + rows.Length > 8192 || supports.Any(a => a.AsSpan().SequenceEqual(rows)))
                        continue;
                    if (!Compatible(x, residual, current.Modulus, rows))
                        continue;
                    supports.Add(rows);
                    entries += rows.Length;
                }
            }
            return supports.Count == current.Additional.Length + 1 ? current :
                current with { Additional = supports.Skip(1).ToArray() };
        }

        private static bool Clears(int[] x, int q, Obstruction failure)
            => ClearsAll(Residual(x, q, 2 * failure.Modulus), failure);

        private static bool ClearsAll(int[] residual, Obstruction failure, int[][]? extra = null)
        {
            if (residual.Any(v => (v & (failure.Modulus - 1)) != 0))
                return false;
            foreach (var rows in failure.Supports.Concat(extra ?? []))
            {
                int right = 0;
                foreach (int h in rows)
                    right ^= residual[h];
                if (right != 0)
                    return false;
            }
            return true;
        }

        // Work on copies of the same parent so each axis can compete.
        // Only accept a step that preserves the witness correction and
        // strictly improves the full modular precision profile.
        private static int[] Refine(int[] x, Obstruction failure, int q, Random rng)
        {
            int m = failure.Modulus;
            if (m >= 2 * q)
                return x;
            var support = failure.Supports.ElementAt(rng.Next(1 + failure.Additional.Length));
            int anchor = support[rng.Next(support.Length)];
            int first = rng.Next(3);
            var best = x;
            if (Inspect(x, q, out _, out _, out long score) == 0)
                return x;
            for (int k = 0; k < 3; k++)
            {
                var next = RepairDigit(x, q, (first + k) % 3, rng, anchor);
                if (next == null)
                    continue;
                Inspect(next, q, out _, out _, out long merit);
                if (merit >= score || !Clears(next, q, failure))
                    continue;
                score = merit;
                best = next;
                if (score == 0)
                    break;
            }
            return best;
        }

        // Revisit a saved obstruction from its own parent. Prefer a digit
        // change, then a different factor gauge, and solve fibres starting
        // at one of the original contradictory equations.
        private static int[]? GuidedTemplate(Obstruction failure, int q, Random rng, Lane lane)
        {
            if (!VerifyObstruction(failure, q))
                throw new InvalidDataException("Invalid scaled obstruction");
            failure = Combine(failure, q, lane.Failed);
            lane.Guided++;
            var selected = ChangeDigit(failure, q, rng);
            if (selected == null && failure.Modulus == q)
            {
                selected = FiberRepair(failure, q, rng.Next(3), rng);
                if (selected != null)
                    lane.FiberCleared++;
            }
            var x = selected ?? Array.ConvertAll(failure.Data, b => (int)b);
            if (selected == null)
            {
                var row = Array.ConvertAll(x, v => (sbyte)(((v + q) & (2 * q - 1)) - q));
                lane.Redistributed += Redistribute(row, q, rng);
                x = Array.ConvertAll(row, v => v & (2 * q - 1));
                x = GaugeCorrection(x, failure, q) ?? x;
            }
            x = Refine(x, failure, q, rng);
            if (!Clears(x, q, failure))
                return null;
            lane.GuidedRepairs++;
            for (int j = 0; j < x.Length; j++)
                x[j] = ((x[j] + q) & (2 * q - 1)) - q;
            if (Inspect(x, q, out _, out _) == 0)
                Enqueue(lane, x, 2 * q, q);
            return x;
        }
    }
}
