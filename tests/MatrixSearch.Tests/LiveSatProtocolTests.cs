using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Checks the LiveSat pipe protocol independently of native solver availability.</summary>
public sealed class LiveSatProtocolTests
{
    /// <summary>Checks compact and extended request codes and identity replies.</summary>
    [Theory]
    [InlineData(47, 2, false, -2)]
    [InlineData(47, 3, false, 3)]
    [InlineData(46, 5, false, -5)]
    [InlineData(40, 7, false, -4007)]
    [InlineData(45, 11, false, -4511)]
    [InlineData(47, 13, false, -4713)]
    [InlineData(42, 13, true, -24213)]
    public void UnchangedReplyPreservesOriginal(int rank, int p, bool blockExplore, int wire)
    {
        int[] original = Enumerable.Range(0, 48 * rank).Select(i => i % p).ToArray();
        byte[] payload = Array.ConvertAll(original, x => (byte)x);
        using var request = new MemoryStream();
        using var reply = new MemoryStream(p == 2 ? [.. payload, 0] : payload);

        var (values, variants) = LiveSatClient.Exchange(request, reply, original, p, 0x12345678, 3000, null, blockExplore);

        Assert.Same(original, values);
        Assert.Empty(variants);
        Assert.Equal(reply.Length, reply.Position);
        request.Position = 0;
        using var reader = new BinaryReader(request);
        Assert.Equal(wire, reader.ReadInt32());
        Assert.Equal(0x12345678, reader.ReadInt32());
        Assert.Equal(3000, reader.ReadInt32());
        Assert.Equal(payload, reader.ReadBytes(payload.Length));
        Assert.Equal(request.Length, request.Position);
    }

    /// <summary>Checks the largest loop request and a changed reply.</summary>
    [Fact]
    public void LoopFrameIncludesCountAndFullMatrixBeforeValues()
    {
        byte[] loop = new byte[128 + 4096 * 16];
        new Random(17).NextBytes(loop);
        int[] original = new int[512];
        byte[] changed = new byte[512];
        changed[^1] = 10;
        using var request = new MemoryStream();
        using var reply = new MemoryStream(changed);

        var (values, variants) = LiveSatClient.Exchange(request, reply, original, 11, -17, 30, loop);

        Assert.Equal(10, values[^1]);
        Assert.Equal(0, original[^1]);
        Assert.Empty(variants);
        request.Position = 0;
        using var reader = new BinaryReader(request);
        Assert.Equal(-10011, reader.ReadInt32());
        Assert.Equal(-17, reader.ReadInt32());
        Assert.Equal(30, reader.ReadInt32());
        Assert.Equal(64, reader.ReadInt32());
        Assert.Equal(loop, reader.ReadBytes(loop.Length));
        Assert.Equal(new byte[512], reader.ReadBytes(512));
        Assert.Equal(request.Length, request.Position);
    }

    /// <summary>Ensures later reads cannot overwrite the lift or earlier variants.</summary>
    [Fact]
    public void BinaryVariantsHaveIndependentStorage()
    {
        const int length = 47 * 48;
        byte[] response = new byte[3 * length + 1];
        response[0] = 3;
        response[length] = 2;
        response[length + 1] = 1;
        response[^1] = 1;
        using var reply = new MemoryStream(response);

        var (values, variants) = LiveSatClient.Exchange(Stream.Null, reply, new int[length], 2, 0, 5, null);

        Assert.Equal(3, values[0]);
        Assert.Equal(2, variants.Length);
        Assert.Equal(1, variants[0][0]);
        Assert.Equal(0, variants[1][0]);
        Assert.Equal(1, variants[1][^1]);
        Assert.Equal(reply.Length, reply.Position);
    }

    /// <summary>Rejects missing, oversized and truncated binary reply payloads.</summary>
    [Theory]
    [InlineData(-1, 0)]
    [InlineData(0, 0)]
    [InlineData(1, 5)]
    [InlineData(1, 1)]
    [InlineData(47 * 48, 1)]
    public void MalformedBinaryReplyFails(int trailingBytes, byte count)
    {
        const int length = 47 * 48;
        byte[] response = new byte[length + trailingBytes];
        if (trailingBytes > 0)
            response[length] = count;
        using var reply = new MemoryStream(response);

        Assert.ThrowsAny<IOException>(() => LiveSatClient.Exchange(Stream.Null, reply, new int[length], 2, 0, 5, null));
    }
}
