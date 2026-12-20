using System.Text.Json;

var worker = new RankLiveUsage(900_000);
var sample = JsonSerializer.SerializeToElement(worker.Measure(901_500, TimeSpan.FromSeconds(4), TimeSpan.FromSeconds(2), 12, TimeSpan.FromSeconds(2)));
if (sample.GetProperty("elapsedSeconds").GetDouble() != 2 ||
    sample.GetProperty("workerCpuSeconds").GetDouble() != 4 ||
    sample.GetProperty("satCpuSeconds").GetDouble() != 2 ||
    sample.GetProperty("cpuSeconds").GetDouble() != 6 ||
    sample.GetProperty("averageCores").GetDouble() != 3 ||
    sample.GetProperty("cpuPercent").GetDouble() != 25 ||
    sample.GetProperty("kernelSeconds").GetDouble() != 1.5 ||
    sample.GetProperty("kernelWallPercent").GetDouble() != 75)
    throw new Exception(sample.ToString());

var resumed = new RankLiveUsage(901_500);
var zero = JsonSerializer.SerializeToElement(resumed.Measure(901_500, TimeSpan.Zero, TimeSpan.Zero, 12));
if (zero.GetProperty("kernelSeconds").GetDouble() != 0 || zero.GetProperty("cpuPercent").GetDouble() != 0)
    throw new Exception(zero.ToString());
Console.WriteLine(JsonSerializer.Serialize(resumed.Sample(901_500)));
