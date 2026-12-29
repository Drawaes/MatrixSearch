using System.Diagnostics;

internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        public sealed class TrajectoryStats
        {
            public long Batches { get; set; }
            public double DeviceMs { get; set; }
            public double WallMs { get; set; }
            public long[] Lanes { get; set; } = new long[3];
            public long[] Gains { get; set; } = new long[3];
            public long[] Records { get; set; } = new long[3];
            public long Rejected { get; set; }
            public long OverCap { get; set; }
            public long OffTarget { get; set; }
            public long Invalid { get; set; }
            public long Joint { get; set; }
            public long GroupMasks { get; set; }
        }

        private static readonly string[] DeviceOperations = [
            "CUDA continuation","CUDA projected descent","CUDA collective"];
        private static readonly int[] Mesh = [3072, .. CrossingCaps, 4096];
        private sealed record DevicePath(Candidate Parent, Trajectory? Entry, int Kind, double Target);

        private static ulong LocalMask(double[] f, int seed)
        {
            // Keep a substantial part of a high-weight cancellation intact.
            // Rotate the subset until the Gram solver has supplied a group.
            int n = f.Length / Width;
            var random = new Random(seed);
            return Enumerable.Range(0, n).OrderByDescending(i => LiveFamily.Weight(f, i * Width) *
                (.55 + random.NextDouble())).Take(random.Next(8, 33)).Aggregate(0UL, (mask, i) => mask | (1UL << i));
        }

        internal double TrajectoryBatch(int slot, int round, int seed, Candidate[] ordinary, List<Candidate> fresh)
        {
            if (Batches[4 + slot] % 12 != 0 || ordinary.Length == 0)
                return 0;
            var p = Portfolios[slot];
            var stats = p.Device;
            var watch = Stopwatch.StartNew();
            int rank = 47 - slot, stride = rank * Width;
            const int lanes = 128;
            double[] batch = new double[stride * lanes], targets = new double[lanes];
            ulong[] masks = new ulong[lanes];
            var jobs = new DevicePath[lanes];
            var entries = p.Entries.OrderByDescending(e => e.Last).ToArray();
            var groups = entries.Where(e => e.GroupMask != 0).ToArray();
            var sources = ordinary.Concat(entries.Select(e => e.Parent)).Concat(p.Pending.OfType<Candidate>())
                .DistinctBy(c => Fingerprint(c.Factors))
                .Where(c => c.Rank == rank && LiveFamily.Norm(c.Factors) is >= 1 and <= 4096 &&
                    c.Loss < 64 && c.Factors.All(double.IsFinite) &&
                    Enumerable.Range(0, rank).All(t => LiveFamily.Weight(c.Factors, t * Width) > 1e-16))
                .OrderBy(c => c.Loss).Take(32).ToArray();
            if (sources.Length == 0)
                return 0;
            var high = sources.Where(c => LiveFamily.Norm(c.Factors) >= 2400).ToArray();
            if (high.Length == 0)
                high = sources;
            var random = new Random(seed);
            int phase = (int)(stats.Batches % 100003);
            ulong all = (1UL << rank) - 1;
            var diverse = p.DiverseParent();
            for (int i = 0; i < lanes; i++)
            {
                int kind = i < 64 ? 0 : i < 96 ? 1 : 2;
                Candidate parent = kind == 0 ? high[(i / 7 + phase) % high.Length] : sources[(i + phase) % sources.Length];
                if (kind == 1 && i % 8 == 7 && diverse != null)
                {
                    parent = diverse;
                    p.Diversity.ProjectedUses++;
                }
                if (kind == 2 && groups.Length > 0 && (i & 3) == 0)
                    parent = groups[(i / 4 + phase) % groups.Length].Parent;
                var key = Id(parent);
                var entry = entries.FirstOrDefault(e => e.Key == key);
                double norm = LiveFamily.Norm(parent.Factors);
                double target = 0;
                masks[i] = all;
                if (kind == 0)
                {
                    // Correct a midpoint first, then take a secant step to
                    // the requested cap. Do not use a different lineage here.
                    target = Math.Min(Mesh[(i + phase) % Mesh.Length] - 1e-7, norm * 1.24);
                    target = Math.Max(target, .80 * norm);
                    targets[i] = Math.Sqrt(norm * target);
                }
                else if (kind == 1)
                {
                    // Vary the inward displacement over four decades.
                    target = targets[i] = Math.Max(1, norm * (1 - Math.Pow(10, -6 + 4 * random.NextDouble())));
                }
                else
                {
                    ulong group = entry?.GroupMask ?? 0;
                    if (group != 0 && i % 2 == 0)
                    {
                        masks[i] = group;
                        stats.GroupMasks++;
                    }
                    else
                        masks[i] = LocalMask(parent.Factors, random.Next());
                    // Avoid unconstrained roundoff or a small outward
                    // movement at the global boundary.
                    if ((i & 1) == 0 || norm > 4095)
                        target = targets[i] = Math.Min(norm, 4096 - 1e-7);
                }
                jobs[i] = new(parent, entry, kind, target);
                var start = parent.Factors;
                if (kind != 2)
                {
                    var neighbor = entry?.Track.Lower.Points.FirstOrDefault() ?? entry?.Track.Upper.Points.FirstOrDefault();
                    start = LiveContinuation.PredictAt(start, neighbor, targets[i]);
                }
                start.CopyTo(batch, i * stride);
                stats.Lanes[kind]++;
            }
            double ms = LiveTrajectoryDevice.Refine(rank, 1, batch, targets, masks);
            for (int i = 0; i < 64; i++)
            {
                var j = jobs[i];
                var mid = batch.AsSpan(i * stride, stride).ToArray();
                if (!mid.All(double.IsFinite) || !(LiveFamily.Norm(mid) is >= 1 and <= 4096))
                    mid = j.Parent.Factors;
                targets[i] = j.Target;
                LiveContinuation.PredictAt(mid, j.Parent.Factors, j.Target).CopyTo(batch, i * stride);
            }
            ms += LiveTrajectoryDevice.Refine(rank, 1, batch, targets, masks);
            stats.Batches++;
            stats.DeviceMs += ms;
            // Check every returned tensor on the CPU. Retain matched-cap
            // winners and the best relative gain in each of the three modes.
            var keep = new Dictionary<int, (double Score, Candidate Point)>();
            for (int i = 0; i < lanes; i++)
            {
                var job = jobs[i];
                var parent = job.Parent;
                int kind = job.Kind;
                var f = batch.AsSpan(i * stride, stride).ToArray();
                if (kind == 2)
                {
                    for (int t = 0; t < rank; t++)
                        if ((masks[i] & (1UL << t)) == 0 &&
                            !f.AsSpan(t * Width, Width).SequenceEqual(parent.Factors.AsSpan(t * Width, Width)))
                            throw new InvalidDataException("Frozen trajectory product changed");
                }
                double norm = NormRatio(f);
                if (!(norm > 0 && norm <= 4096) || job.Target > 0 && Math.Abs(norm - job.Target) > 1e-6)
                {
                    stats.Rejected++;
                    if (!double.IsFinite(norm) || norm <= 0)
                        stats.Invalid++;
                    else if (norm > 4096)
                        stats.OverCap++;
                    else
                        stats.OffTarget++;
                    continue;
                }
                double loss = Loss(f);
                if (!double.IsFinite(loss))
                {
                    stats.Rejected++;
                    stats.Invalid++;
                    continue;
                }
                bool gain = loss < parent.Loss;
                if (gain)
                    stats.Gains[kind]++;
                if (kind == 1 && gain && norm < NormRatio(parent.Factors))
                    stats.Joint++;
                if (!gain && loss > 4 * parent.Loss)
                    continue;
                var c = Link(new(rank, round, i, 0, 0, "jacobian", loss, f), parent, DeviceOperations[kind]);
                if (job.Entry is { } owner && loss < (owner.BestPoint?.Loss ?? owner.Parent.Loss))
                    owner.BestPoint = c;
                if (p.RememberPoint(c, job.Entry))
                    stats.Records[kind]++;
                if (gain)
                    Offer(-kind - 1, loss / parent.Loss, c);
                foreach (int cap in Mesh)
                    if (norm <= cap)
                    {
                        Offer(cap, loss, c);
                        break;
                    }
            }
            fresh.AddRange(keep.Values.Select(x => x.Point).DistinctBy(c => Fingerprint(c.Factors)));
            stats.WallMs += watch.Elapsed.TotalMilliseconds;
            return ms;

            void Offer(int key, double score, Candidate point)
            {
                if (!keep.TryGetValue(key, out var best) || score < best.Score)
                    keep[key] = (score, point);
            }
        }
    }
}
