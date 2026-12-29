global using System.Text.Json;
global using MatrixMath;
global using static MatrixResearch.Require;

namespace MatrixResearch;

internal static class Require
{
    internal static void Check(bool value, string message)
    {
        if (!value)
            throw new InvalidDataException(message);
    }
}

/// <summary>Consumes named options for the research apps.</summary>
public sealed class Options(string[] args)
{
    private readonly List<string> remaining = [.. args];
    /// <summary>Consumes a switch with no value.</summary>
    public bool Flag(string name) => remaining.Remove("--" + name);
    /// <summary>Reads a list ending at the next option.</summary>
    public string[] Values(string name, params string[] fallback)
    {
        int start = remaining.IndexOf("--" + name);
        if (start < 0)
            return fallback;
        string[] values = remaining.Skip(start + 1).TakeWhile(s => !s.StartsWith("--")).ToArray();
        Check(values.Length > 0, $"Expected value for --{name}");
        remaining.RemoveRange(start, 1 + values.Length);
        return values;
    }
    /// <summary>Reads one optional string.</summary>
    public string? Text(string name) => Values(name).SingleOrDefault();
    /// <summary>Reads an integer in the requested range.</summary>
    public int Number(string name, int fallback, int min = 0, int max = int.MaxValue)
    {
        int v = Text(name) is string s ? int.Parse(s) : fallback;
        Check(v >= min && v <= max, $"Invalid --{name}");
        return v;
    }
    /// <summary>Rejects any remaining arguments.</summary>
    public void Finish() => Check(remaining.Count == 0, "Unexpected arguments " + string.Join(' ', remaining));
    /// <summary>Writes compact JSON when an output path is supplied.</summary>
    public static void Write(string? path, object data)
    {
        if (path is null)
            return;
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        File.WriteAllText(path, JsonSerializer.Serialize(data) + "\n");
    }
}
