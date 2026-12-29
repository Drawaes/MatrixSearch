using System.Diagnostics;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        internal sealed record Edit(Relation? Relation, int Drop, Shear? Shear);
        internal sealed record PathResult(int[] Factors, int Distance, Edit[] Path);

        // A bounded search from a single verified sample. Each child is an
        // exact sum. Recompute all three kernels after every step because
        // changing the free leg can unlock a different orientation.
        internal sealed class Descent(int p, int denominator = 1)
        {
            private const int GridPrime = 251;
            private readonly DependencySearch search = new(p == 0 ? GridPrime : p);
            private readonly List<Edit> path = [];
            private readonly HashSet<string> seen = [];
            public readonly List<PathResult> Ends = [];
            public readonly List<int[]> Intermediates = [];
            public readonly ReductionStats Stats = new();
            public PathResult? Best;
            private int nodes;
            private int[] root = [];

            public void Run(int[] f)
            {
                root = f;
                seen.Add(Key(Pack(f), p));
                Visit(f, 0, true, 257);
                foreach (PathResult end in Ends)
                    Replay(end);
                if (Best != null)
                    Replay(Best);
            }

            private void Replay(PathResult result)
            {
                int[] f = root;
                foreach (Edit step in result.Path)
                {
                    f = p == 0 ? search.GridCollapse(f, step.Relation!, step.Drop) ??
                        throw new InvalidDataException("Grid relation replay failed") :
                        step.Shear != null ? search.Apply(f, step.Shear) : search.Collapse(f, step.Relation!, step.Drop);
                    Verify(f, p, denominator);
                    if (f.Length > 47 * Width && f.Length < root.Length && result.Factors.Length < f.Length)
                        Intermediates.Add(f);
                }
                if (!f.AsSpan().SequenceEqual(result.Factors))
                    throw new InvalidDataException("Reduction replay mismatch");
            }

            private void Visit(int[] f, int depth, bool probe, int previous)
            {
                nodes++;
                var a = p == 0 ? search.Analyze(Array.ConvertAll(f, v => Mod(v, GridPrime)), false) : search.Analyze(f, probe);
                if (p == 0)
                {
                    Stats.GridCandidates += a.Relations.Count;
                    a.Distance = 257;
                }
                Stats.Orientations += 3;
                Stats.Relations += a.Relations.Count;
                Stats.MultiTerm += a.Relations.Count(r => r.Weight > 2);
                if (a.Distance == 1)
                    Stats.OneAway++;
                if (a.Distance > 0)
                    Stats.BestPositive = Math.Min(Stats.BestPositive, a.Distance);
                if (path.Count > 0 && path[^1].Shear != null && a.Distance < previous)
                    Stats.Improvements++;
                if (path.Count > 0 && path[^1].Relation is { Cell: >= 0 } && a.Distance == 0)
                    Stats.ResidualClosures++;
                if (f.Length > 47 * Width && (Best == null || f.Length < Best.Factors.Length ||
                    f.Length == Best.Factors.Length && (a.Distance < Best.Distance ||
                    a.Distance == Best.Distance && path.Count > Best.Path.Length)))
                    Best = new(f, a.Distance, path.ToArray());

                void Follow(int[] g, Edit step)
                {
                    if (!seen.Add(Key(Pack(g), p)))
                        return;
                    Verify(g, p, denominator);
                    if (step.Relation is { Cell: >= 0 })
                        Stats.ResidualMoves++;
                    path.Add(step);
                    int next = depth + (g.Length < f.Length ? 1 : 0);
                    if (g.Length < f.Length)
                    {
                        Stats.Collapses++;
                        if (p == 0)
                            Stats.GridCollapses++;
                        Stats.MaxDepth = Math.Max(Stats.MaxDepth, next);
                        if (next > 1)
                            Stats.MultiStep++;
                    }
                    if (g.Length <= 47 * Width)
                        Ends.Add(new(g, 0, path.ToArray()));
                    if (nodes < 18 && g.Length >= 47 * Width)
                        Visit(g, next, step.Relation is { Cell: >= 0 } && path.Count < 3, a.Distance);
                    path.RemoveAt(path.Count - 1);
                }

                if (a.Move is { } move)
                {
                    Stats.Shears++;
                    if (move.Weight > 2)
                        Stats.MultiShears++;
                    if (move.Score <= 256)
                        Stats.Targeted++;
                    Follow(search.Apply(f, move), new(null, -1, move));
                }
                if (a.Distance == 1 && a.OneAway is { } residual && path.Count < 3)
                {
                    int tried = 0;
                    for (int i = 0; i < residual.Coefficients.Length && tried < 3; i++)
                    {
                        if (residual.Coefficients[i] == 0)
                            continue;
                        Follow(search.Collapse(f, residual, i), new(residual, i, null));
                        tried++;
                    }
                }
                foreach (var relation in a.Relations.OrderByDescending(r => r.Weight > 2))
                {
                    for (int i = 0; i < relation.Coefficients.Length; i++)
                    {
                        if (relation.Coefficients[i] == 0)
                            continue;
                        if (seen.Count >= 64)
                            return;
                        var child = p == 0 ? search.GridCollapse(f, relation, i) : search.Collapse(f, relation, i);
                        if (child != null)
                            Follow(child, new(relation, i, null));
                    }
                }
            }
        }

        private static int[] Unpack(Parent x) => Expand(MemoryMarshal.Cast<byte, sbyte>(x.Data));

        // Parallel workers only read immutable samples. Commit verified results
        // in sample order on the owner of the graph and the pending queue.
        private Parent? ReduceSamples(int route, List<Parent> fresh, int source, HashSet<string> observed,
            List<Parent> continuations, Journal? journal = null)
        {
            int p = Routes[route].P;
            if (fresh.Count == 0)
                return null;
            int den = p == 0 && Routes[route].Rank == 48 ? 16 : 1;
            long tick = Stopwatch.GetTimestamp();
            var samples = fresh.OrderBy(x => x.Data.Length).Take(4)
                .Concat(fresh.OrderByDescending(x => x.Changed)).Distinct().Take(8).ToArray();
            var jobs = new Descent[samples.Length];
            Parallel.For(0, samples.Length, new ParallelOptions { MaxDegreeOfParallelism = 4 }, i =>
            {
                var work = jobs[i] = new Descent(p, den);
                work.Run(Unpack(samples[i]));
            });
            Reduction.Samples += jobs.Length;
            foreach (var job in jobs)
            {
                var s = job.Stats;
                Reduction.Orientations += s.Orientations;
                Reduction.Relations += s.Relations;
                Reduction.MultiTerm += s.MultiTerm;
                Reduction.Collapses += s.Collapses;
                Reduction.GridCandidates += s.GridCandidates;
                Reduction.GridCollapses += s.GridCollapses;
                Reduction.MultiStep += s.MultiStep;
                Reduction.MaxDepth = Math.Max(Reduction.MaxDepth, s.MaxDepth);
                Reduction.OneAway += s.OneAway;
                Reduction.ResidualMoves += s.ResidualMoves;
                Reduction.ResidualClosures += s.ResidualClosures;
                Reduction.BestPositive = Math.Min(Reduction.BestPositive, s.BestPositive);
                Reduction.Shears += s.Shears;
                Reduction.MultiShears += s.MultiShears;
                Reduction.Targeted += s.Targeted;
                Reduction.Improvements += s.Improvements;
                foreach (var end in job.Ends)
                {
                    Reduction.Endpoints++;
                    Minimum = Math.Min(Minimum, end.Factors.Length / Width);
                    Inspect(Pack(end.Factors), p, den, source, observed: observed, journal: journal);
                }
                foreach (var intermediate in job.Intermediates)
                {
                    var bytes = Pack(intermediate);
                    if (!observed.Add(Key(bytes, p)))
                        continue;
                    Reduction.IntermediateOffers++;
                    if (p == 2 && intermediate.Length <= 54 * Width)
                        ObserveBinary(source, intermediate, false, journal);
                    else
                        fresh.Add(new Parent(MemoryMarshal.AsBytes(bytes.AsSpan()).ToArray(), 0, null));
                }
            }
            var pick = jobs.Select((job, i) => (job.Best, i)).Where(x => x.Best != null)
                .OrderBy(x => x.Best!.Factors.Length).ThenBy(x => x.Best!.Distance)
                .ThenByDescending(x => x.Best!.Path.Length).FirstOrDefault();
            Parent? result = null;
            if (pick.Best is { } best && (p != 0 || best.Path.Length != 0))
            {
                result = samples[pick.i];
                if (best.Path.Length != 0)
                {
                    var bytes = MemoryMarshal.AsBytes(Pack(best.Factors).AsSpan()).ToArray();
                    result = new(bytes, Changed(Unpack(result), best.Factors), null);
                    fresh.Add(result);
                    if (journal?.Independent == true)
                        journal.TrackReduction(result, samples[pick.i]);
                    if (p == 2 && best.Factors.Length <= 54 * Width)
                        continuations.Add(result);
                }
            }
            Reduction.CpuMs += Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            return result;
        }
    }
}
