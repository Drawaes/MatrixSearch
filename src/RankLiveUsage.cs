using System.Diagnostics;

// Device time survives checkpoints. Keep all three baselines local to this worker.
internal sealed class RankLiveUsage(double initialKernelMs)
{
    private readonly TimeSpan initialCpu = ProcessCpu();
    private readonly long start = Stopwatch.GetTimestamp();

    private static TimeSpan ProcessCpu()
    {
        using var process = Process.GetCurrentProcess();
        return process.TotalProcessorTime;
    }

    internal object Sample(double kernelMs, TimeSpan sat = default) =>
        Measure(kernelMs, ProcessCpu() - initialCpu, Stopwatch.GetElapsedTime(start), Environment.ProcessorCount, sat);

    internal object Measure(double kernelMs, TimeSpan cpu, TimeSpan elapsed, int logicalProcessors, TimeSpan sat = default)
    {
        double elapsedSeconds = elapsed.TotalSeconds;
        double averageCores = elapsedSeconds > 0 ? (cpu + sat).TotalSeconds / elapsedSeconds : 0;
        double kernelSeconds = (kernelMs - initialKernelMs) / 1000;
        return new
        {
            elapsedSeconds,
            cpuScope = "search worker and LiveSat children",
            logicalProcessors,
            workerCpuSeconds = cpu.TotalSeconds,
            satCpuSeconds = sat.TotalSeconds,
            cpuSeconds = (cpu + sat).TotalSeconds,
            averageCores,
            cpuPercent = 100 * averageCores / logicalProcessors,
            kernelSeconds,
            kernelWallPercent = elapsedSeconds > 0 ? 100 * kernelSeconds / elapsedSeconds : 0
        };
    }
}
