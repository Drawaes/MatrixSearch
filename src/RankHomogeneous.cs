internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        internal readonly record struct HomogeneousCheck(int NewSpill, int RatioMismatch, bool LinearCompatible)
        {
            internal int Violations => NewSpill + RatioMismatch;
            internal bool Quiet => Violations == 0;
        }

        // All reductions use the parent's J. K_0 annihilates a candidate residual precisely
        // when its remainder is a scalar multiple of the parent's remainder.
        internal sealed class HomogeneousQuotient(int p, ushort[]?[] rows, byte[] parent)
        {
            private readonly int anchor = Array.FindIndex(parent, v => v != 0);
            internal const int MaxFeedback = 6;

            internal HomogeneousCheck Check(int[] residual, List<(int Cell, int Weight)[]>? cuts = null)
            {
                Span<byte> reduced = stackalloc byte[4096];
                for (int i = 0; i < reduced.Length; i++)
                    reduced[i] = (byte)Mod(residual[i], p);
                for (int i = 0; i < reduced.Length; i++)
                {
                    if (reduced[i] == 0 || rows[i] is not { } pivot)
                        continue;
                    int f = p - reduced[i];
                    foreach (ushort pk in pivot)
                    {
                        int j = pk >> 4;
                        reduced[j] = (byte)((reduced[j] + f * (pk & 15)) % p);
                    }
                }

                int inv = anchor < 0 ? 0 : Reciprocal(parent[anchor], p);
                int ratio = anchor < 0 ? 0 : reduced[anchor] * inv % p;
                Span<int> spill = stackalloc int[MaxFeedback];
                Span<int> mismatch = stackalloc int[MaxFeedback];
                int ns = 0, nm = 0;
                for (int i = 0; i < reduced.Length; i++)
                {
                    if (parent[i] == 0)
                    {
                        if (reduced[i] == 0)
                            continue;
                        if (ns < spill.Length)
                            spill[ns] = i;
                        ns++;
                    }
                    else if (reduced[i] != ratio * parent[i] % p)
                    {
                        if (nm < mismatch.Length)
                            mismatch[nm] = i;
                        nm++;
                    }
                }

                // Interleave both kinds so new support cannot crowd out violated old ratios.
                if (cuts != null)
                    for (int i = 0; i < Math.Max(ns, nm) && cuts.Count < MaxFeedback; i++)
                    {
                        if (i < nm)
                            cuts.Add(LiftGuard(mismatch[i], inv));
                        if (i < ns && cuts.Count < MaxFeedback)
                            cuts.Add(LiftGuard(spill[i], inv));
                    }
                return new(ns, nm, ns == 0 && nm == 0 && ratio == 0);
            }

            // Pull back e_i - (parent_i / parent_anchor) e_anchor through the pivot elimination.
            private (int Cell, int Weight)[] LiftGuard(int cell, int inv)
            {
                Span<byte> w = stackalloc byte[4096];
                w.Clear();
                w[cell] = 1;
                if (parent[cell] != 0)
                    w[anchor] = (byte)Mod(-parent[cell] * inv, p);
                for (int k = cell - 1; k >= 0; k--)
                {
                    if (rows[k] is not { } pivot)
                        continue;
                    int dot = 0;
                    for (int j = 1; j < pivot.Length; j++)
                        dot += (pivot[j] & 15) * w[pivot[j] >> 4];
                    w[k] = (byte)Mod(-dot, p);
                }
                List<(int, int)> guard = [];
                for (int i = 0; i <= cell; i++)
                    if (w[i] != 0)
                        guard.Add((i, w[i]));
                return [.. guard];
            }
        }

        internal static HomogeneousQuotient ParentReduction(MultiWitnessProfile profile, int[] x, int[] residual)
        {
            if (profile.Reduction != null && profile.Reduction.TryGetTarget(out var cached))
                return cached;
            ComputeMultiWitnessObstructionCore(x, profile.P, profile.ContentHash, 24, residual, out var reduction);
            if (reduction == null)
                throw new InvalidOperationException("Expected a nonzero parent remainder.");
            profile.Reduction?.SetTarget(reduction);
            return reduction;
        }
    }
}
