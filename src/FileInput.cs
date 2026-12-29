using System.Security.Cryptography;
using System.Text.Json;

internal static class FileInput
{
    internal static T ReadJson<T>(string path)
    {
        using FileStream input = File.OpenRead(path);
        return Deserialize<T>(input);
    }

    // A checkpoint or witness can be replaced between opening and replaying it.
    // Keep one handle for both the object we verify and its provenance.
    internal static T ReadJson<T>(string path, out string sha256)
    {
        using FileStream input = File.OpenRead(path);
        T value = Deserialize<T>(input);
        input.Position = 0;
        sha256 = Sha256(input);
        return value;
    }

    private static T Deserialize<T>(FileStream input) =>
        JsonSerializer.Deserialize<T>(input) ?? throw new InvalidDataException($"Missing JSON value in {input.Name}");

    internal static string Sha256(string path)
    {
        using FileStream input = File.OpenRead(path);
        return Sha256(input);
    }

    private static string Sha256(Stream input)
    {
        Span<byte> digest = stackalloc byte[SHA256.HashSizeInBytes];
        SHA256.HashData(input, digest);
        return Convert.ToHexString(digest);
    }
}
