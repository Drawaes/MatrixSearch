using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

internal sealed class LiveSatClient : IDisposable
{
    private const int Length = 47 * 48;
    private readonly Lock gate = new();
    private Process? child;
    private SafeFileHandle? job;
    private bool disposed, busy;

    // One caller owns the pipes until the entire reply has been checked.
    internal int[] Repair(int[] original, int p, int seed, int milliseconds)
    {
        if (p is not (2 or 3 or 5)) throw new ArgumentOutOfRangeException(nameof(p));
        if (milliseconds <= 0) throw new ArgumentOutOfRangeException(nameof(milliseconds));
        if (original.Length != Length || original.Any(v => (uint)v >= p))
            throw new ArgumentException("Expected 2256 canonical residues", nameof(original));

        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            if (busy) throw new InvalidOperationException("LiveSat is already processing a request");
            busy = true;
        }

        try
        {
            Task<int[]> reply;
            lock (gate)
            {
                ObjectDisposedException.ThrowIf(disposed, this);
                if (child is null || child.HasExited) Start();
                Stream input = child!.StandardInput.BaseStream, output = child.StandardOutput.BaseStream;
                // Sync pipe writes can block too. Keep both directions under the same deadline.
                reply = Task.Run(() => Exchange(input, output, original, p, seed, milliseconds));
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
            var result = reply.Result;
            if (result.AsSpan().SequenceEqual(original)) return original;
            int modulus = p == 2 ? 4 : p;
            if (result.Any(v => v >= modulus) || Errors(result, modulus) > (p == 2 ? 0 : Errors(original, p)))
                throw new IOException("LiveSat returned an invalid repair");
            return result;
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

    private static int[] Exchange(Stream input, Stream output, int[] original, int p, int seed, int milliseconds)
    {
        using var writer = new BinaryWriter(input, System.Text.Encoding.UTF8, leaveOpen: true);
        writer.Write(p);
        writer.Write(seed);
        writer.Write(milliseconds);
        writer.Write(Array.ConvertAll(original, v => (byte)v));
        writer.Flush();
        byte[] values = new byte[Length];
        output.ReadExactly(values);
        return Array.ConvertAll(values, v => (int)v);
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
        string exe = Path.Combine(AppContext.BaseDirectory, "LiveSat", "LiveSat.exe");
        if (!File.Exists(exe))
            exe = Path.GetFullPath("tools/LiveSat/bin/Release/net10.0/win-x64/LiveSat.exe");
        if (!File.Exists(exe)) throw new FileNotFoundException("Build LiveSat first", exe);

        // The worker waits for its first frame until assigned. Closing the only job
        // handle also terminates a native solve if the search process dies abruptly.
        job = CreateJobObjectW(0, 0);
        var limits = new ExtendedLimits { LimitFlags = 0x2000 }; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (job.IsInvalid || !SetInformationJobObject(job, 9, ref limits, Marshal.SizeOf<ExtendedLimits>()))
            throw new Win32Exception();
        child = Process.Start(new ProcessStartInfo(exe, "--worker")
        {
            UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true
        }) ?? throw new IOException("LiveSat did not start");
        if (!AssignProcessToJobObject(job, child.SafeHandle)) throw new Win32Exception();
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
