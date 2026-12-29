using System.Numerics;

namespace MatrixMath;

// Default(Rational) is zero, including in freshly allocated dense arrays.
/// <summary>A reduced fraction with a positive denominator. Its default value is zero.</summary>
public readonly record struct Rational
{
    /// <summary>Signed numerator in lowest terms.</summary>
    public BigInteger Numerator { get; }
    private readonly BigInteger denominatorMinusOne;
    /// <summary>Positive denominator in lowest terms.</summary>
    public BigInteger Denominator => denominatorMinusOne + 1;
    /// <summary>Whether the numerator is zero.</summary>
    public bool IsZero => Numerator.IsZero;
    /// <summary>Reduces n/d, rejecting a zero denominator.</summary>
    public Rational(BigInteger n, BigInteger d)
    {
        if (d.IsZero)
            throw new DivideByZeroException();
        if (n.IsZero)
            return;
        if (d.Sign < 0)
        { n = -n; d = -d; }
        var gcd = d.IsOne ? BigInteger.One : BigInteger.GreatestCommonDivisor(n, d);
        Numerator = n / gcd;
        denominatorMinusOne = d / gcd - 1;
    }
    /// <summary>Parses an integer or a fraction separated by a slash.</summary>
    public static Rational Parse(string s)
    {
        int i = s.IndexOf('/');
        return i < 0 ? new(BigInteger.Parse(s), 1) : new(BigInteger.Parse(s[..i]), BigInteger.Parse(s[(i + 1)..]));
    }
    /// <summary>Formats the reduced value as an integer or a fraction.</summary>
    public override string ToString() => Denominator.IsOne ? Numerator.ToString() : $"{Numerator}/{Denominator}";
    /// <summary>Embeds an integer exactly.</summary>
    public static implicit operator Rational(int n) => new(n, 1);
    /// <summary>Embeds an arbitrary precision integer exactly.</summary>
    public static implicit operator Rational(BigInteger n) => new(n, 1);
    /// <summary>Converts the numerator and denominator to binary64 before division.</summary>
    public static explicit operator double(Rational q) => (double)q.Numerator / (double)q.Denominator;
    /// <summary>Negates the numerator.</summary>
    public static Rational operator -(Rational x) => new(-x.Numerator, x.Denominator);
    /// <summary>Adds two fractions.</summary>
    public static Rational operator +(Rational x, Rational y) =>
        x.IsZero ? y : y.IsZero ? x : x.Denominator == y.Denominator
            ? new(x.Numerator + y.Numerator, x.Denominator)
            : new(x.Numerator * y.Denominator + y.Numerator * x.Denominator, x.Denominator * y.Denominator);
    /// <summary>Subtracts two fractions.</summary>
    public static Rational operator -(Rational x, Rational y) => x + -y;
    /// <summary>Multiplies two fractions.</summary>
    public static Rational operator *(Rational x, Rational y) =>
        x.IsZero || y.IsZero ? default : new(x.Numerator * y.Numerator, x.Denominator * y.Denominator);
    /// <summary>Divides by a nonzero fraction.</summary>
    public static Rational operator /(Rational x, Rational y) => new(x.Numerator * y.Denominator, x.Denominator * y.Numerator);
    /// <summary>Reduces a fraction whose denominator is invertible in the given field.</summary>
    public int Mod(PrimeField field) => field.Reduce((int)(Numerator % field.P) * field.Inverse((int)(Denominator % field.P)));
}

/// <summary>An indexed vector of rational coefficients. Arithmetic removes zero entries.</summary>
public sealed class Sparse : Dictionary<int, Rational>
{
    /// <summary>Creates the zero vector.</summary>
    public Sparse() { }
    /// <summary>Copies the coordinates of a vector.</summary>
    public Sparse(Sparse source) : base(source) { }
    /// <summary>Adds a coefficient at one index.</summary>
    public void Increment(int key, Rational amount)
    {
        if (amount.IsZero)
            return;
        var next = this.GetValueOrDefault(key) + amount;
        if (next.IsZero)
            Remove(key);
        else
            this[key] = next;
    }
    /// <summary>Adds a multiple of another vector in place.</summary>
    public void Accumulate(Sparse other, Rational factor)
    {
        if (factor.IsZero)
            return;
        foreach (var (i, x) in other)
            Increment(i, factor * x);
    }
    /// <summary>Returns a scaled copy.</summary>
    public Sparse Scaled(Rational scale)
    {
        Sparse result = [];
        result.Accumulate(this, scale);
        return result;
    }
}

// Track column operations. Reduce(b) returns (r, x) with b + A*x = r.
// Unrepresented pivot coordinates of r are retained as obstruction witnesses.
/// <summary>Incremental column elimination over the rationals with optional kernel tracking.</summary>
public sealed class Elimination
{
    private readonly Dictionary<int, (Sparse Pivot, Sparse Weights)> pivots = [];
    /// <summary>Number of independent columns inserted.</summary>
    public int Rank => pivots.Count;
    /// <summary>Indices of the pivot rows.</summary>
    public IEnumerable<int> Pins => pivots.Keys;

    /// <summary>Returns the residual b + A*x and the coefficients x. A nonnegative index also tracks the new column.</summary>
    public (Sparse Residual, Sparse Weights) Reduce(Sparse column, int index = -1)
    {
        Sparse work = new(column), rest = [], weights = [];
        if (index >= 0)
            weights[index] = 1;
        while (work.Count > 0)
        {
            int h = work.Keys.Min();
            var c = work[h];
            if (c.IsZero)
            { work.Remove(h); continue; }
            if (!pivots.TryGetValue(h, out var pair))
            {
                rest[h] = c;
                work.Remove(h);
                continue;
            }
            work.Accumulate(pair.Pivot, -c);
            weights.Accumulate(pair.Weights, -c);
        }
        return (rest, weights);
    }

    /// <summary>Adds an independent column and returns null, or returns its dependence on previously indexed columns.</summary>
    public Sparse? Insert(Sparse column, int index = -1)
    {
        var (r, w) = Reduce(column, index);
        if (r.Count == 0)
            return w;
        int k = r.Keys.Min();
        var scale = 1 / r[k];
        pivots.Add(k, (r.Scaled(scale), w.Scaled(scale)));
        return null;
    }
}

// A signed exponent allows Laurent terms. Keep the zero polynomial empty.
/// <summary>A finite sum of rational multiples of integer powers, including negative powers.</summary>
public sealed class Laurent
{
    private readonly Sparse terms = [];
    /// <summary>Coefficient of a power, or zero for a missing term.</summary>
    public Rational this[int degree] => terms.GetValueOrDefault(degree);
    /// <summary>Nonzero exponents in ascending order.</summary>
    public IEnumerable<int> Support => terms.Keys.Order();
    /// <summary>Combines repeated degrees and discards zeros.</summary>
    public Laurent(params (int Degree, Rational Value)[] values)
    {
        foreach (var (degree, value) in values)
            terms.Increment(degree, value);
    }
    /// <summary>Convolves the coefficients with checked exponent arithmetic.</summary>
    public static Laurent operator *(Laurent a, Laurent b)
    {
        Laurent result = new();
        foreach (var (i, x) in a.terms)
            foreach (var (j, y) in b.terms)
                result.terms.Increment(checked(i + j), x * y);
        return result;
    }
    /// <summary>Adds like powers.</summary>
    public static Laurent operator +(Laurent a, Laurent b)
    {
        Laurent result = new();
        result.terms.Accumulate(a.terms, 1);
        result.terms.Accumulate(b.terms, 1);
        return result;
    }
}
