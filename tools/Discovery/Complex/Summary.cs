static class Summary
{
    sealed record Run(string Start, int Rank, int Seed, string Method, string Field,
        double Final, double Imag, double Peak, double Ms, bool Hit)
    {
        public static Run Read(string line)
        {
            var p = line.Split(',');
            return new(p[0], int.Parse(p[1]), int.Parse(p[2]), p[3], p[4],
                double.Parse(p[7]), double.Parse(p[9]), double.Parse(p[11]), double.Parse(p[16]), p[17].Length > 0);
        }
    }

    static double Median(IEnumerable<double> values)
    {
        double[] x = values.Order().ToArray();
        return (x[(x.Length - 1) / 2] + x[x.Length / 2]) / 2;
    }

    public static void Write(string path)
    {
        using var output = new StreamWriter(Path.Combine(path, "summary.csv"));
        output.WriteLine("Batch,Start,Rank,Method,Pairs,MedianR,MedianC,BestR,BestC,MedianImagC,MedianPeakR,MedianPeakC,MedianMsR,MedianMsC,WinsC1pct,WinsR1pct,ExactR,ExactC");
        foreach (string dir in Directory.EnumerateDirectories(path).Order())
        {
            string file = Path.Combine(dir, "runs.csv");
            if (!File.Exists(file))
                continue;
            var runs = File.ReadLines(file).Skip(1).Select(Run.Read).OrderBy(r => r.Start)
                .ThenByDescending(r => r.Rank).ThenBy(r => r.Method).ThenBy(r => r.Seed).ToArray();
            foreach (var group in runs.GroupBy(r => (r.Start, r.Rank, r.Method)))
            {
                var (start, rank, method) = group.Key;
                var re = group.Where(r => r.Field == "R").ToArray();
                var im = group.Where(r => r.Field == "C").ToArray();
                if (!re.Select(r => r.Seed).SequenceEqual(im.Select(r => r.Seed)) || re.Length * 2 != group.Count())
                    throw new InvalidDataException(file);
                var pairs = re.Zip(im).ToArray();
                int c = pairs.Count(p => p.Second.Final < 0.99 * p.First.Final);
                int r = pairs.Count(p => p.First.Final < 0.99 * p.Second.Final);
                output.WriteLine($"{Path.GetFileName(dir)},{start},{rank},{method},{re.Length}," +
                    $"{Median(re.Select(x => x.Final)):G9},{Median(im.Select(x => x.Final)):G9}," +
                    $"{re.Min(x => x.Final):G9},{im.Min(x => x.Final):G9},{Median(im.Select(x => x.Imag)):G9}," +
                    $"{Median(re.Select(x => x.Peak)):G9},{Median(im.Select(x => x.Peak)):G9}," +
                    $"{Median(re.Select(x => x.Ms)):F2},{Median(im.Select(x => x.Ms)):F2},{c},{r}," +
                    $"{re.Count(x => x.Hit)},{im.Count(x => x.Hit)}");
            }
        }
    }
}
