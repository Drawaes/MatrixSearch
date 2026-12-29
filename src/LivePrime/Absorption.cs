using System.Buffers;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        internal static (int[] X, int Errors, int Absorbed) AbsorbAndRefill(int[] x, int p)
        {
            var (y, errors, absorbed, _) = AbsorbAndRefillCore(x, p, knownErrors: -1, ownsFactors: false);
            return (y, errors, absorbed);
        }

        // A mode step owns its output. Archive callers must keep the original factors intact.
        private static (int[] X, int Errors, int Absorbed, bool PrecheckedFeasible) AbsorbAndRefillCore(
            int[] x, int p, int knownErrors, bool ownsFactors)
        {
            if (FullFeasible(x, p))
                return (x, knownErrors >= 0 ? knownErrors : CountFieldErrors(x, p), 0, true);

            int[] y = ownsFactors ? x : (int[])x.Clone();
            int rank = y.Length / Width;
            int cells = 256 * (rank + 16);
            int[] rented = ArrayPool<int>.Shared.Rent(cells);
            try
            {
                int errors = RefillInPlace(y, p, rented.AsSpan(0, cells), out int absorbed);
                return (y, errors, absorbed, false);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }

        private static int RefillInPlace(int[] y, int p, Span<int> matrix, out int absorbed)
        {
            Span<int> residual = stackalloc int[4096];
            Span<int> inverse = p <= 256 ? stackalloc int[p] : new int[p];
            for (int i = 1; i < p; ++i)
                inverse[i] = Reciprocal(i, p);

            absorbed = 0;
            for (int pass = 0; pass < 6; pass++)
            {
                int before = absorbed;
                for (int axis = 0; axis < 3; axis++)
                    if (AbsorbAxis(y, p, axis, matrix, residual, ref absorbed))
                        return 0;

                // Restoring a missing coordinate can introduce dependencies on other axes.
                bool changed = before != absorbed;
                for (int axis = 0; axis < 3; axis++)
                    changed |= RestoreLegSpan(y, p, axis, residual, inverse);

                // Leave one pass to restore paired ranks after a matrix-rank lift.
                if (pass < 5)
                    for (int axis = 0; axis < 3; axis++)
                        changed |= RestoreRankSum(y, p, axis, residual, inverse);
                if (!changed)
                    break;
            }

            for (int offset = 0; offset < y.Length; offset += 16)
                if (!y.AsSpan(offset, 16).ContainsAnyExcept(0))
                    y[offset + offset / Width % 16] = 1;
            return CountFieldErrors(y, p);
        }

        // Absorb each dependent B ⊗ C column into the A legs at the pivots. This
        // preserves all tensor entries, even if the resulting A leg vanishes.
        // A true return signals an exact solution at or below the requested rank.
        private static bool AbsorbAxis(int[] y, int p, int a, Span<int> matrix, Span<int> residual, ref int absorbed)
        {
            int n = y.Length / Width;
            int b = (a + 1) % 3, c = (a + 2) % 3;
            Span<int> pivots = n <= 64 ? stackalloc int[n] : new int[n];
            Span<bool> active = n <= 64 ? stackalloc bool[n] : new bool[n];
            active.Clear();
            Span<int> paired = matrix[..(256 * n)];
            paired.Clear();
            for (int t = 0; t < n; t++)
                WritePairColumn(y, t, b, c, p, paired, n, t);

            int rank = ReducePairs(paired, n, n, p, pivots);
            if (rank == n)
                return false;

            FieldResidual(y, p, residual);
            if (!residual.ContainsAnyExcept(0))
                return true;

            foreach (int slot in pivots[..rank])
                active[slot] = true;

            for (int t = 0; t < n; t++)
            {
                if (active[t])
                    continue;

                for (int i = 0; i < rank; i++)
                {
                    int scale = paired[i * n + t];
                    if (scale == 0)
                        continue;
                    int dest = Width * pivots[i] + 16 * a;
                    int source = Width * t + 16 * a;
                    for (int h = 0; h < 16; h++)
                        y[dest + h] = (y[dest + h] + scale * y[source + h]) % p;
                }
                y.AsSpan(Width * t, Width).Clear();
            }

            int count = 0;
            foreach (int t in pivots[..rank])
            {
                if (y.AsSpan(Width * t + 16 * a, 16).ContainsAnyExcept(0))
                    pivots[count++] = t;
                else
                {
                    y.AsSpan(Width * t, Width).Clear();
                    active[t] = false;
                }
            }
            absorbed += n - count;

            // Keep the original residual for the exact test. A change here is a solver error.
            Span<int> after = stackalloc int[4096];
            FieldResidual(y, p, after);
            if (!after.SequenceEqual(residual))
                throw new InvalidDataException("Paired absorption changed the tensor.");

            if (count > 0 && TryCloseReducedSpan(y, p, a, pivots[..count], matrix, residual))
                return true;

            RefillAxis(y, p, a, active, matrix, residual);
            return false;
        }

        private static void WritePairColumn(ReadOnlySpan<int> y, int term, int b, int c, int p,
            Span<int> matrix, int stride, int column)
        {
            var left = y.Slice(Width * term + 16 * b, 16);
            var right = y.Slice(Width * term + 16 * c, 16);
            for (int j = 0; j < 16; j++)
            {
                int factor = left[j];
                if (factor == 0)
                    continue;
                for (int k = 0; k < 16; k++)
                    matrix[(16 * j + k) * stride + column] = factor * right[k] % p;
            }
        }

        // Row reduce [B ⊙ C | R] in place. Full-rank, unaugmented inputs need only
        // forward elimination. In all other cases the top rows give the coefficients.
        private static int ReducePairs(Span<int> matrix, int columns, int stride, int p, Span<int> pivots)
        {
            int rank = 0;
            for (int column = 0; column < columns && rank < 256; column++)
            {
                int pivot = rank;
                while (pivot < 256 && matrix[pivot * stride + column] == 0)
                    pivot++;
                if (pivot == 256)
                    continue;

                var row = matrix.Slice(rank * stride, stride);
                if (pivot != rank)
                {
                    var other = matrix.Slice(pivot * stride, stride);
                    for (int j = column; j < stride; j++)
                        (row[j], other[j]) = (other[j], row[j]);
                }
                int inv = Reciprocal(row[column], p);
                if (inv != 1)
                    for (int j = column; j < stride; j++)
                        row[j] = row[j] * inv % p;

                for (int i = rank + 1; i < 256; i++)
                    EliminatePair(matrix.Slice(i * stride, stride), row, column, p);
                if (!pivots.IsEmpty)
                    pivots[rank] = column;
                rank++;
            }

            if (!pivots.IsEmpty && rank != stride)
                for (int i = rank - 1; i > 0; i--)
                {
                    var row = matrix.Slice(i * stride, stride);
                    for (int j = 0; j < i; j++)
                        EliminatePair(matrix.Slice(j * stride, stride), row, pivots[i], p);
                }
            return rank;
        }

        private static void EliminatePair(Span<int> destination, ReadOnlySpan<int> row, int pivot, int p)
        {
            int f = destination[pivot];
            if (f == 0)
                return;
            destination[pivot] = 0;
            for (int j = pivot + 1; j < destination.Length; j++)
                destination[j] = Mod(destination[j] - f * row[j], p);
        }

        private static bool TryCloseReducedSpan(int[] y, int p, int a, ReadOnlySpan<int> slots,
            Span<int> matrix, ReadOnlySpan<int> residual)
        {
            int n = slots.Length;
            int stride = n + 16;
            var aug = matrix[..(256 * stride)];
            aug.Clear();
            for (int i = 0; i < n; i++)
                WritePairColumn(y, slots[i], (a + 1) % 3, (a + 2) % 3, p, aug, stride, i);
            for (int pair = 0; pair < 256; pair++)
            {
                var row = aug.Slice(pair * stride, stride);
                for (int i = 0; i < 16; i++)
                    row[n + i] = residual[Index47(a, i, pair)];
                // A zero row on the left cannot produce a nonzero residual.
                if (row[n..].ContainsAnyExcept(0) && !row[..n].ContainsAnyExcept(0))
                    return false;
            }

            Span<int> pivots = stackalloc int[256];
            if (ReducePairs(aug, n, stride, p, pivots) != n || aug[(n * stride)..].ContainsAnyExcept(0))
                return false;

            for (int i = 0; i < n; i++)
            {
                int offset = Width * slots[i] + 16 * a;
                for (int j = 0; j < 16; j++)
                    y[offset + j] = (y[offset + j] + aug[i * stride + n + j]) % p;
            }
            if (CountFieldErrors(y, p) != 0)
                throw new InvalidDataException("Exact paired solve failed tensor replay.");
            return true;
        }
    }
}
