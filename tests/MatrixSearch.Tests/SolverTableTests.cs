using System.Security.Cryptography;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Checks the tables deployed through a MatrixSearch project reference.</summary>
public sealed class SolverTableTests
{
    /// <summary>Verifies the four uncompressed tables against their canonical digests.</summary>
    [Theory]
    [InlineData("RankAffine.json", "9499645F791D6016804DA776D52671FD18A6C4B38F39F6AB171942D735975194")]
    [InlineData("RankParents.bin", "C6C401D774F8001E99D057DD671E420D1439B883965E30D752FE74C6D973298E")]
    [InlineData("RankBorders.bin", "DEE55C68F7670D223932F43B34E1210EEA0F0393D45A213542F9B2C465F9679C")]
    [InlineData("RankCoreSupport.bin", "5E658F0D841E7EFDFB612EE8CF95FEAFBC363A167C9F2FE9D4EBCD634FC90307")]
    public void ReferencingProjectGetsVerifiedTables(string name, string hash)
    {
        Assert.DoesNotContain(name, typeof(SolverTables).Assembly.GetManifestResourceNames());
        Assert.NotEmpty(SolverTables.ReadBytes(name, hash));
    }

    /// <summary>Checks the deployed Brotli files and the bytes consumed by the solver.</summary>
    [Theory]
    [InlineData("RankChartPoints.br", "00AF539A8C7C92995914616DAE52F0BA802DF61B6D7CC9DA6E474C54284509A7",
        "A70756F5C3F90A82100CD2AC9473EB25A2B3F494AE3B691AC0A14F4772DAB46E")]
    [InlineData("RankSix.br", "327E1E509848D209200F484758B95268E136196AF2496BE0707AF2441CD43BF0",
        "6ECF91EB239AA17BF52A00DBCCC33FD0CD81FB9B30983ECD59E192F1061B58E6")]
    [InlineData("RankNine.br", "7EC5601FE0D6552066EBC6F73868DD90ECCA435E0E49B63FFD9E100989122327",
        "77FA5F7AABE652BE4A8A17B62222D4F7DF866576751A2F89ED467166A350EB15")]
    public void BrotliTablesMatchCompressedAndDecodedDigests(string name, string compressed, string decoded)
    {
        Assert.DoesNotContain(name, typeof(SolverTables).Assembly.GetManifestResourceNames());
        var bytes = SolverTables.ReadBrotli(name, compressed, SHA256.HashData);
        Assert.Equal(decoded, Convert.ToHexString(bytes));
    }

    /// <summary>Exercises deployment and decoding failures in an isolated directory.</summary>
    [Fact]
    public void MissingAndCorruptTablesIdentifyTheAffectedFile()
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(directory.FullName, "missing.bin");
            var missing = Assert.Throws<FileNotFoundException>(() => SolverTables.ReadBytes(path, ""));
            Assert.Equal(path, missing.FileName);

            File.WriteAllBytes(path, [1, 2, 3]);
            var corrupt = Assert.Throws<InvalidDataException>(() => SolverTables.ReadBytes(path, new string('0', 64)));
            Assert.Contains(path, corrupt.Message);

            string brotli = Path.Combine(directory.FullName, "invalid.br");
            File.WriteAllBytes(brotli, [0xff, 0xff, 0xff, 0xff]);
            var invalid = Assert.Throws<InvalidDataException>(() =>
                SolverTables.ReadBrotli(brotli, new string('0', 64), SHA256.HashData));
            Assert.Contains(brotli, invalid.Message);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
