internal sealed class Tree
{
    sealed class Node
    {
        internal readonly Node?[] Children = new Node[Step.Menu.Length];
        internal int Visits;
        internal double Total;
    }

    readonly Node root = new();
    readonly List<Node> path = [];
    int deepest;
    internal int[] Propose(Random rng)
    {
        var node = root;
        path.Clear();
        path.Add(root);
        var schedule = new int[Experiment.Phases];
        for (int t = 0; t < schedule.Length; t++)
        {
            var unseen = Enumerable.Range(0, node.Children.Length).Where(i => node.Children[i] == null).ToArray();
            if (unseen.Length > 0)
            {
                int action = unseen[rng.Next(unseen.Length)];
                schedule[t] = action;
                path.Add(node.Children[action] = new Node());
                deepest = Math.Max(deepest, t + 1);
                for (int j = t + 1; j < schedule.Length; j++)
                    schedule[j] = rng.Next(Step.Menu.Length);
                break;
            }
            double Uct(int a)
            {
                var child = node.Children[a]!;
                return child.Total / child.Visits + .04 * Math.Sqrt(Math.Log(node.Visits) / child.Visits);
            }
            int choice = Enumerable.Range(0, node.Children.Length).MaxBy(Uct);
            schedule[t] = choice;
            node = node.Children[choice]!;
            path.Add(node);
        }
        return schedule;
    }

    internal void Update(double reward)
    {
        foreach (var n in path)
        {
            n.Visits++;
            n.Total += reward;
        }
    }
    internal object Snapshot() => new { deepest, visits = root.Children.Select(n => n?.Visits ?? 0) };
}

internal sealed class Evolution
{
    readonly List<(int[] Genes, double Reward)> pool = [];
    internal static int[] Uniform(Random rng) =>
        Enumerable.Range(0, Experiment.Phases).Select(_ => rng.Next(Step.Menu.Length)).ToArray();

    internal int[] Propose(Random rng)
    {
        if (pool.Count < 16)
            return Uniform(rng);
        int[] Tournament() => Enumerable.Range(0, 3).Select(_ => pool[rng.Next(pool.Count)]).MaxBy(p => p.Reward).Genes;
        var x = Tournament().ToArray();
        var y = Tournament();
        int split = rng.Next(1, x.Length);
        Array.Copy(y, split, x, split, x.Length - split);
        int mutate = rng.Next(x.Length);
        for (int i = 0; i < x.Length; i++)
            if (i == mutate || rng.NextDouble() < .1)
                x[i] = (x[i] + rng.Next(1, Step.Menu.Length)) % Step.Menu.Length;
        return x;
    }

    internal void Update(int[] genes, double reward)
    {
        pool.Add((genes, reward));
        if (pool.Count > 16)
            pool.RemoveAt(pool.IndexOf(pool.MinBy(p => p.Reward)));
    }
}

// Off-policy tabular Q learning, one reverse TD pass over each real trajectory.
internal sealed class Learner(bool penalize)
{
    sealed record Row(double[] Q, int[] Visits);
    readonly Dictionary<int, Row> table = [];
    readonly List<(int Key, int Action, double LogError)> trajectory = [];

    static int Key(int phase, Metrics m)
    {
        int bin = m.Error switch { < .16 => 0, < .21 => 1, < .30 => 2, < .50 => 3, < .9 => 4, < 1.25 => 5, _ => 6 };
        return 100 * phase + 10 * bin + (m.Ratio > 32 ? 1 : 0);
    }
    internal int Choose(int phase, Metrics m, Random? rng, double epsilon)
    {
        int key = Key(phase, m);
        if (!table.TryGetValue(key, out var row))
        {
            if (rng == null)
                return 0;
            row = table[key] = new Row(new double[Step.Menu.Length], new int[Step.Menu.Length]);
        }
        int action = Enumerable.Range(0, row.Q.Length).MaxBy(a => row.Visits[a] == 0 ? double.NegativeInfinity : row.Q[a]);
        if (rng != null)
        {
            int[] fresh = Enumerable.Range(0, row.Q.Length).Where(a => row.Visits[a] == 0).ToArray();
            if (fresh.Length > 0)
                action = fresh[rng.Next(fresh.Length)];
            else if (rng.NextDouble() < epsilon)
                action = rng.Next(row.Q.Length);
            trajectory.Add((key, action, Experiment.Log(m, penalize)));
        }
        return action;
    }

    internal void Update(Metrics terminal)
    {
        double next = Experiment.Log(terminal, penalize), future = 0;
        for (int i = trajectory.Count - 1; i >= 0; i--)
        {
            var (key, action, logError) = trajectory[i];
            var row = table[key];
            double target = logError - next + future;
            double alpha = 1.0 / Math.Min(6, ++row.Visits[action]);
            row.Q[action] += alpha * (target - row.Q[action]);
            next = logError;
            future = Enumerable.Range(0, row.Q.Length).Where(a => row.Visits[a] != 0).Max(a => row.Q[a]);
        }
        trajectory.Clear();
    }
    internal object Snapshot() => table;
    internal void Restore(string json)
    {
        foreach (var pair in System.Text.Json.JsonSerializer.Deserialize<Dictionary<int, Row>>(json)!)
            table.Add(pair.Key, pair.Value);
    }
}

