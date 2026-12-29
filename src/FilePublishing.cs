using System.Text.Json;
using System.Text.Json.Serialization;

internal static partial class Program
{
    internal static readonly JsonSerializerOptions Json = new()
    {
        WriteIndented = true,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals
    };

    internal static void Save(string path, object value, string? backup = null) =>
        Publish(path, output => JsonSerializer.Serialize(output, value, Json), backup, optionalUpdate: false);

    // Checkpoints use the same strict numeric format as LoadCheckpoint.
    // A nonfinite intermediate must never replace the last recoverable state.
    internal static void SaveCheckpoint(string path, RankGpu.Checkpoint checkpoint, string? backup = null) =>
        Publish(path, output => JsonSerializer.Serialize(output, checkpoint), backup, optionalUpdate: false);

    internal static void SaveCheckpoint(string path, ReadOnlyMemory<byte> snapshot, string? backup) =>
        Publish(path, output => output.Write(snapshot.Span), backup, optionalUpdate: false);

    // A monitoring reader on Windows can temporarily prevent replacement.
    // Only an intermediate report can be skipped. The initial and terminal
    // reports, checkpoints, manifests and certificates must be published.
    internal static bool SaveStatus(string path, object value, bool intermediate)
        => Publish(path, output => JsonSerializer.Serialize(output, value, Json), null, intermediate, status: true);

    private static bool Publish(string path, Action<Stream> write, string? backup, bool optionalUpdate, bool status = false)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        // Persist the contents before publishing the replacement name after a power loss.
        using (var output = new FileStream(path + ".tmp", FileMode.Create, FileAccess.Write, FileShare.None))
        {
            write(output);
            output.Flush(flushToDisk: !optionalUpdate);
        }
        // A delete-sharing reader can follow a checkpoint into the backup.
        // Windows then reports ERROR_UNABLE_TO_REMOVE_REPLACED (1175) on
        // the next rotation. Retry the same flushed file, preserving both names.
        int retries = optionalUpdate ? 3 : backup != null || status ? 125 : 8;
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                if (backup != null && File.Exists(path))
                    File.Replace(path + ".tmp", path, backup, true);
                else
                    File.Move(path + ".tmp", path, true);
                return true;
            }
            catch (Exception error) when (OperatingSystem.IsWindows() &&
                error is UnauthorizedAccessException or IOException && (error.HResult & 0xffff) is 5 or 32 or 33 or 1175)
            {
                if (attempt >= retries)
                {
                    if (optionalUpdate && File.Exists(path))
                        return false;
                    throw;
                }
                Thread.Sleep(attempt < 5 ? 10 << attempt : backup == null ? 160 : 250);
            }
        }
    }
}
