using System.Numerics;

namespace MatrixMath;

// Small prime fields used by the matrix searches. Rows contain canonical residues.
/// <summary>Row arithmetic for prime moduli up to 127. Input rows use canonical residues.</summary>
public sealed class PrimeField
{
    /// <summary>The field characteristic.</summary>
    public int P { get; }
    private readonly int[] inverse;
    /// <summary>Checks primality and constructs an inverse table.</summary>
    public PrimeField(int p)
    {
        if (p is < 2 or > 127)
            throw new ArgumentOutOfRangeException(nameof(p));
        for (int d = 2; d * d <= p; d++)
            if (p % d == 0)
                throw new ArgumentException("Expected a prime modulus");
        P = p;
        inverse = new int[p];
        inverse[1] = 1;
        for (int i = 2; i < p; i++)
            inverse[i] = p - (p / i) * inverse[p % i] % p;
    }

    /// <summary>Returns the least nonnegative residue.</summary>
    public int Reduce(int x) { int r = x % P; return r < 0 ? r + P : r; }
    /// <summary>Returns the inverse of a nonzero residue.</summary>
    public int Inverse(int x)
    {
        int r = Reduce(x);
        return r == 0 ? throw new DivideByZeroException() : inverse[r];
    }
    /// <summary>Raises a residue to a signed integer power.</summary>
    public int Power(int x, int degree)
    {
        x = degree < 0 ? Inverse(x) : Reduce(x);
        int y = 1;
        for (long n = Math.Abs((long)degree); n != 0; n >>= 1)
        {
            if ((n & 1) != 0)
                y = Reduce(y * x);
            x = Reduce(x * x);
        }
        return y;
    }

    /// <summary>Adds scale times src to dest. The two spans may be identical.</summary>
    public void AddMultiple(Span<int> dest, ReadOnlySpan<int> src, int scale)
    {
        if (src.Length != dest.Length)
            throw new ArgumentException("Mismatched row lengths");
        scale = Reduce(scale);
        if (scale == 0)
            return;
        int i = 0, width = Vector<int>.Count;
        if (Vector.IsHardwareAccelerated && dest.Length >= width)
        {
            // 0 <= x < p² < 2^16. The approximate quotient is at most one too small.
            Vector<int> factor = new(scale), modulus = new(P), reciprocal = new(65536 / P);
            for (; i <= dest.Length - width; i += width)
            {
                var x = new Vector<int>(dest[i..]) + factor * new Vector<int>(src[i..]);
                var r = x - ((x * reciprocal) >> 16) * modulus;
                (r - (Vector.GreaterThanOrEqual(r, modulus) & modulus)).CopyTo(dest[i..]);
            }
        }
        for (; i < dest.Length; i++)
            dest[i] = (dest[i] + scale * src[i]) % P;
    }

    /// <summary>Reduces rows in place and returns the pivot columns. Trailing augmented entries cannot be pivots.</summary>
    public int[] Pivots(int[][] rows, int columns)
    {
        List<int> pivots = [];
        for (int j = 0; j < columns && pivots.Count < rows.Length; j++)
        {
            int n = pivots.Count, i = n;
            while (i < rows.Length && rows[i][j] == 0)
                i++;
            if (i == rows.Length)
                continue;
            (rows[i], rows[n]) = (rows[n], rows[i]);
            int[] pivot = rows[n];
            int k = Inverse(pivot[j]);
            if (k != 1)
                AddMultiple(pivot.AsSpan(j), pivot.AsSpan(j), k - 1);
            foreach (var row in rows)
                if (row != pivot && row[j] != 0)
                    AddMultiple(row.AsSpan(j), pivot.AsSpan(j), -row[j]);
            pivots.Add(j);
        }
        return [.. pivots];
    }
}
