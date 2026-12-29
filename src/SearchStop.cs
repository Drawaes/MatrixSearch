// Stop at a batch boundary so the search can publish its final checkpoint.
// The console raises CancelKeyPress on another thread.
internal sealed class SearchStop : IDisposable
{
    private readonly string? _path;
    private volatile bool _cancelled;

    internal SearchStop(string? path = null)
    {
        _path = path;
        Console.CancelKeyPress += Cancel;
    }

    internal bool IsRequested => _cancelled || (_path != null && File.Exists(_path));

    private void Cancel(object? sender, ConsoleCancelEventArgs args)
    {
        args.Cancel = true;
        _cancelled = true;
    }

    public void Dispose() => Console.CancelKeyPress -= Cancel;
}
