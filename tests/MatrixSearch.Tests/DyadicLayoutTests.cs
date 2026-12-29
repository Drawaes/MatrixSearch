using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Locks the interchange format to the layout in native/dyadic.cu.</summary>
public sealed class DyadicLayoutTests
{
    /// <summary>Checks header padding, the 48 inline coefficients and value copy behavior.</summary>
    [Fact]
    public void OperationMatchesNativeLayout()
    {
        Assert.Equal(232, Unsafe.SizeOf<DyadicOperation>());
        Assert.False(RuntimeHelpers.IsReferenceOrContainsReferences<DyadicOperation>());
        DyadicOperation op = new() { Kind = 5, First = 1, Second = 2, Leg = 3, Other = 4 };
        for (int i = 0; i < 48; i++)
            op.Auxiliary[i] = 100 + i;
        var copy = op;
        copy.Auxiliary[0] = 0;
        ReadOnlySpan<int> words = MemoryMarshal.Cast<DyadicOperation, int>(new ReadOnlySpan<DyadicOperation>(in op));
        Assert.Equal([5, 1, 2, 3, 4, 0], words[..6]);
        Assert.Equal(Enumerable.Range(100, 48), words[10..].ToArray());
    }

    /// <summary>Checks roundtrip and GPU slot offsets on two different terms.</summary>
    [Fact]
    public void TermsOccupyThreeContiguousRows()
    {
        var source = Enumerable.Range(-48, 96).ToArray();
        var terms = DyadicGpu.Unpack(source, 2);
        Assert.Equal(source, DyadicGpu.Pack(terms));
        var second = Assert.Single(DyadicGpu.Unpack(source, 1, 48));
        Assert.Equal(source[48..64], second.U);
        Assert.Equal(source[64..80], second.V);
        Assert.Equal(source[80..], second.W);
        Assert.Throws<ArgumentException>(() => DyadicGpu.Pack([second with { W = [0] }]));
    }
}
