using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

internal sealed class LiveSatClient : IDisposable
{
    private const int Length = 47 * 48;
    private readonly Lock gate = new();
    private Process? child;
    private TimeSpan retiredCpu, lastCpu;
    private SafeFileHandle? job;
    private bool disposed, busy;
    private int[][] variants = [];

    private TimeSpan ChildCpu()
    {
        if (child == null) return TimeSpan.Zero;
        try { lastCpu = child.TotalProcessorTime; }
        catch (Exception e) when (e is InvalidOperationException or Win32Exception or NotSupportedException)
        {
            // Keep the last observation if the OS has already reaped the worker.
        }
        return lastCpu;
    }

    internal TimeSpan CpuTime
    {
        get { lock (gate) return retiredCpu + ChildCpu(); }
    }

    // Drain once after Repair, before starting another request on this client.
    internal int[][] TakeBinaryVariants()
    {
        lock (gate)
        {
            if (busy) throw new InvalidOperationException("LiveSat request still running");
            var result = variants;
            variants = [];
            return result;
        }
    }

    // One caller owns the pipes until the entire reply has been checked.
    internal int[] Repair(int[] original, int p, int seed, int milliseconds, byte[]? loop = null, bool blockExplore = false)
    {
        if (p is not (2 or 3 or 5 or 7 or 11 or 13)) throw new ArgumentOutOfRangeException(nameof(p));
        if (milliseconds <= 0) throw new ArgumentOutOfRangeException(nameof(milliseconds));
        int rank = original.Length / 48;
        bool useBlockExplore = blockExplore && loop == null && p is 7 or 11 or 13;
        bool invalid = loop == null
            ? original.Length % 48 != 0 || rank is < 40 or > 47 || (p == 2 && rank != 47)
            : p is not (7 or 11 or 13) || original.Length % 8 != 0 || original.Length is < 8 or > 512 || loop.Length != 128 + 4096 * 16;
        if (invalid || original.Any(v => (uint)v >= p))
            throw new ArgumentException("Expected canonical residues for a supported rank", nameof(original));

        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            if (busy) throw new InvalidOperationException("LiveSat is already processing a request");
            variants = [];
            busy = true;
        }

        try
        {
            Task<(int[] Values, int[][] Variants)> reply;
            lock (gate)
            {
                ObjectDisposedException.ThrowIf(disposed, this);
                if (child is null || child.HasExited) Start();
                Stream input = child!.StandardInput.BaseStream, output = child.StandardOutput.BaseStream;
                // Sync pipe writes can block too. Keep both directions under the same deadline.
                reply = Task.Run(() => Exchange(input, output, original, p, seed, milliseconds, loop, useBlockExplore));
            }
            // A synchronous timed wait also works when all pool threads are busy.
            int wait = (int)Math.Min(int.MaxValue, milliseconds + 1500L);
            try
            {
                if (!reply.Wait(wait)) throw new TimeoutException($"LiveSat exceeded {wait} ms");
            }
            catch (AggregateException e)
            {
                throw new IOException("LiveSat pipe exchange failed", e.GetBaseException());
            }
            var (result, extra) = reply.Result;
            bool unchanged = result.AsSpan().SequenceEqual(original);
            int modulus = p == 2 ? 4 : p;
            int origErrors = loop == null && p != 2 ? Errors(original, p) : 0;
            int blockExploreCap = 64 + 10 * Math.Max(0, 47 - rank);
            int maxAllowedErrors = p == 2
                ? 0
                : useBlockExplore
                    ? Math.Max(origErrors, blockExploreCap)
                    : origErrors;
            if (!unchanged && (result.Any(v => (uint)v >= modulus) ||
                (useBlockExplore && result.Chunk(16).Any(leg => leg.All(v => v == 0))) ||
                (loop == null && Errors(result, modulus) > maxAllowedErrors)))
                throw new IOException("LiveSat returned an invalid repair");
            foreach (var y in extra)
                if (y.Any(v => v > 1) || y.AsSpan().SequenceEqual(original) ||
                    y.Chunk(16).Any(leg => !leg.Contains(1)) || Errors(y, 2) != 0)
                    throw new IOException("LiveSat returned an invalid binary variant");
            lock (gate) variants = extra;
            return unchanged ? original : result;
        }
        catch (Exception e)
        {
            lock (gate) Stop();
            if (e is Win32Exception or InvalidOperationException)
                throw new IOException("LiveSat worker unavailable", e);
            throw;
        }
        finally
        {
            lock (gate) busy = false;
        }
    }

    private static (int[], int[][]) Exchange(Stream input, Stream output, int[] original, int p, int seed, int milliseconds, byte[]? loop, bool blockExplore = false)
    {
        using var writer = new BinaryWriter(input, System.Text.Encoding.UTF8, leaveOpen: true);
        int rank = original.Length / 48;
        int wire = blockExplore
            ? -(20000 + 100 * rank + p)
            : p == 2 ? -2 : rank == 47 && p <= 7 ? p : rank == 46 && p <= 7 ? -p : -(100 * rank + p);
        writer.Write(loop == null ? wire : -(10000 + p));
        writer.Write(seed);
        writer.Write(milliseconds);
        if (loop != null)
        {
            writer.Write(original.Length / 8);
            writer.Write(loop);
        }
        writer.Write(Array.ConvertAll(original, v => (byte)v));
        writer.Flush();
        byte[] values = new byte[original.Length];
        int[] ReadVector()
        {
            output.ReadExactly(values);
            return Array.ConvertAll(values, v => (int)v);
        }
        var result = ReadVector();
        int count = p == 2 ? output.ReadByte() : 0;
        if ((uint)count > 4) throw new IOException("Invalid LiveSat variant count");
        int[][] extra = new int[count][];
        for (int i = 0; i < count; i++) extra[i] = ReadVector();
        return (result, extra);
    }

    private static int Errors(int[] x, int modulus)
    {
        int errors = 0;
        for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
        for (int c = 0; c < 16; c++)
        {
            int d = a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4 ? 1 : 0;
            for (int t = 0; t < x.Length; t += 48)
                d -= x[t + a] * x[t + 16 + b] * x[t + 32 + c];
            if (d % modulus != 0) errors++;
        }
        return errors;
    }

    private void Start()
    {
        Stop();
        // Build.cs writes the apphost of the current host beside its native solver libraries.
        bool windows = OperatingSystem.IsWindows();
        string executable = windows ? "LiveSat.exe" : "LiveSat";
        string rid = windows ? "win-x64" : $"linux-{RuntimeInformation.OSArchitecture.ToString().ToLowerInvariant()}";
        string exe = Path.Combine(AppContext.BaseDirectory, "LiveSat", executable);
        if (!File.Exists(exe))
            exe = Path.GetFullPath(Path.Combine("tools", "LiveSat", "bin", rid, executable));
        if (!File.Exists(exe)) throw new FileNotFoundException("Build LiveSat first", exe);

        // The worker waits for its first frame until assigned. Closing the only job
        // handle also terminates a native solve if the search process dies abruptly.
        // Linux has no job objects; there the worker exits on the closed pipe before
        // its next request.
        if (windows)
        {
            job = CreateJobObjectW(0, 0);
            var limits = new ExtendedLimits { LimitFlags = 0x2000 }; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if (job.IsInvalid || !SetInformationJobObject(job, 9, ref limits, Marshal.SizeOf<ExtendedLimits>()))
                throw new Win32Exception();
        }
        child = Process.Start(new ProcessStartInfo(exe, "--worker")
        {
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true
        }) ?? throw new IOException("LiveSat did not start");
        if (job != null && !AssignProcessToJobObject(job, child.SafeHandle)) throw new Win32Exception();
    }

    private void Stop()
    {
        job?.Dispose();
        job = null;
        if (child is null) return;
        try
        {
            if (!child.WaitForExit(250))
            {
                child.Kill();
                child.WaitForExit(500);
            }
        }
        catch (InvalidOperationException) { } // Exited between wait and kill.
        finally
        {
            retiredCpu += ChildCpu();
            lastCpu = TimeSpan.Zero;
            child.StandardInput.BaseStream.Dispose();
            child.StandardOutput.Dispose();
            child.Dispose();
            child = null;
        }
    }

    public void Dispose()
    {
        lock (gate)
        {
            disposed = true;
            Stop();
        }
    }

    // Win-x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION. All other fields are zero.
    [StructLayout(LayoutKind.Explicit, Size = 144)]
    private struct ExtendedLimits
    {
        [FieldOffset(16)] internal uint LimitFlags;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern SafeFileHandle CreateJobObjectW(nint attributes, nint name);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetInformationJobObject(SafeFileHandle job, int infoClass, ref ExtendedLimits limits, int size);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AssignProcessToJobObject(SafeFileHandle job, SafeProcessHandle process);
}
