using System.IO.Compression;
using System.Security.Cryptography;

internal static class SolverTables
{
    internal static Stream Embedded(string name) =>
        typeof(SolverTables).Assembly.GetManifestResourceStream(name)
        ?? throw new InvalidDataException($"Missing embedded solver input '{name}'.");

    private static FileStream Open(string name)
    {
        string directory = Path.GetDirectoryName(typeof(SolverTables).Assembly.Location) ?? AppContext.BaseDirectory;
        string path = Path.Combine(directory, "tables", name);
        try
        {
            return new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.SequentialScan);
        }
        catch (IOException ex) when (ex is FileNotFoundException or DirectoryNotFoundException)
        {
            throw new FileNotFoundException(
                $"Missing solver table '{path}'. Rebuild or deploy the tables directory with MatrixSearch.", path, ex);
        }
    }

    // Verify binary catalogues before parsing any length fields. Read the same bytes
    // from memory when decoding the many small records in the parent and border tables.
    internal static byte[] ReadBytes(string name, string sha256)
    {
        using var file = Open(name);
        byte[] data = GC.AllocateUninitializedArray<byte>(checked((int)file.Length));
        file.ReadExactly(data);
        ReadOnlySpan<byte> content = data;
        if (name.EndsWith(".json", StringComparison.Ordinal))
            content = content.TrimEnd("\r\n"u8); // Single-line JSON may have a Git checkout line ending.
        if (Convert.ToHexString(SHA256.HashData(content)) != sha256)
            throw new InvalidDataException($"Solver table '{file.Name}' failed SHA-256 verification.");
        return data;
    }

    // Hash the compressed input as it is decoded. The lazy caller retains only the
    // checked result, without allocating a second buffer for the compressed catalogue.
    internal static T ReadBrotli<T>(string name, string sha256, Func<Stream, T> decode)
    {
        using var file = Open(name);
        using var hash = SHA256.Create();
        using var input = new CryptoStream(file, hash, CryptoStreamMode.Read);
        using var data = new BrotliStream(input, CompressionMode.Decompress);
        try
        {
            T result = decode(data);
            // Reach EOF on the underlying stream as well to finalize the hash.
            if (data.ReadByte() != -1 || input.ReadByte() != -1)
                throw new InvalidDataException("Trailing data.");
            if (Convert.ToHexString(hash.Hash!) != sha256)
                throw new InvalidDataException("SHA-256 verification failed.");
            return result;
        }
        catch (Exception ex) when (ex is InvalidDataException or EndOfStreamException or InvalidOperationException)
        {
            throw new InvalidDataException($"Invalid solver table '{file.Name}'. {ex.Message}", ex);
        }
    }
}
