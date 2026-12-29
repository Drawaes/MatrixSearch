internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        internal static int[] IdentityFrame48()
        {
            int[] f = new int[48];
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    f[16 * a + 5 * i] = 1;
            return f;
        }

        internal static bool IsIdentityFrame48(int[]? frame)
        {
            if (frame is not { Length: 48 })
                return true;
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        if (frame[16 * a + 4 * i + j] != (i == j ? 1 : 0))
                            return false;
            return true;
        }

        private static void Invert4x4Mod(ReadOnlySpan<int> mat, Span<int> invOut, int p)
        {
            Span<int> aug = stackalloc int[32];
            aug.Clear();
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 4; j++)
                    aug[8 * i + j] = Mod(mat[4 * i + j], p);
                aug[8 * i + 4 + i] = 1;
            }
            for (int col = 0; col < 4; col++)
            {
                int piv = col;
                while (piv < 4 && aug[8 * piv + col] == 0)
                    piv++;
                if (piv == 4)
                {
                    invOut.Clear();
                    for (int d = 0; d < 4; d++)
                        invOut[5 * d] = 1;
                    return;
                }
                if (piv != col)
                    for (int j = col; j < 8; j++)
                        (aug[8 * col + j], aug[8 * piv + j]) = (aug[8 * piv + j], aug[8 * col + j]);
                int inv = Reciprocal(aug[8 * col + col], p);
                for (int j = col; j < 8; j++)
                    aug[8 * col + j] = aug[8 * col + j] * inv % p;
                for (int i = 0; i < 4; i++)
                {
                    if (i == col || aug[8 * i + col] == 0)
                        continue;
                    int f = aug[8 * i + col];
                    for (int j = col; j < 8; j++)
                        aug[8 * i + j] = Mod(aug[8 * i + j] - f * aug[8 * col + j], p);
                }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    invOut[4 * i + j] = aug[8 * i + 4 + j];
        }

        // Map sheared factors y back to original unsheared coordinates via
        // L_a^{orig} = H_a * L_a * H_{(a+1)%3}^{-1}, where H_a = M_a^{-1} is stored in basisInv48.
        internal static int[] UnapplyBasisFrame(ReadOnlySpan<int> y, int[] basisInv48, int p)
        {
            int[] orig = new int[y.Length];
            if (IsIdentityFrame48(basisInv48))
                ReducedCoordinates(y, p, orig).CopyTo(orig);
            else
                RestoreOriginalFrame(y, basisInv48, p, orig);
            return orig;
        }

        private static void RestoreOriginalFrame(ReadOnlySpan<int> y, int[] basisInv48, int p, Span<int> orig)
        {
            // Reduce before multiplying so signed representatives cannot overflow
            // the four-term sums. Each matrix is consumed into tmp before we
            // write its output, so signed inputs can use orig as scratch.
            y = ReducedCoordinates(y, p, orig);
            var hInverse = ReducedCoordinates(basisInv48, p, stackalloc int[Width]);
            Span<int> hForward = stackalloc int[48];
            for (int a = 0; a < 3; a++)
                Invert4x4Mod(hInverse.Slice(16 * a, 16), hForward.Slice(16 * a, 16), p);

            Span<int> tmp = stackalloc int[16];
            for (int t = 0; t < y.Length; t += Width)
            {
                for (int a = 0; a < 3; a++)
                {
                    var hLeft = hInverse.Slice(16 * a, 16);
                    var hRight = hForward.Slice(16 * ((a + 1) % 3), 16);
                    var mat = y.Slice(t + 16 * a, 16);
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++)
                                s += hLeft[4 * i + k] * mat[4 * k + j];
                            tmp[4 * i + j] = s % p;
                        }
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++)
                                s += tmp[4 * i + k] * hRight[4 * k + j];
                            orig[t + 16 * a + 4 * i + j] = s % p;
                        }
                }
            }
        }
    }
}
