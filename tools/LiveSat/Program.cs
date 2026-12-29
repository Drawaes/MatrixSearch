using System.Diagnostics;
using System.Text.Json;

if (args is ["--worker"]) return LiveRepair.Serve();

if (args.Length != 4 || !int.TryParse(args[2], out int seed) ||
    !int.TryParse(args[3], out int milliseconds) || milliseconds <= 0)
{
    Console.Error.WriteLine("Usage: LiveSat <input.json> <output.json> <seed> <milliseconds>");
    return 2;
}

try
{
    var input = JsonSerializer.Deserialize<int[]>(File.ReadAllText(args[0]));
    if (input is not { Length: 47 * 48 } || input.Any(v => v is < 0 or > 2))
        throw new InvalidDataException("Expected 2256 F3 residues in 0..2.");

    var result = Search(input.Select(v => v == 2 ? -1 : v).ToArray(), new Random(seed), milliseconds);
    File.WriteAllText(args[1], JsonSerializer.Serialize(result.Select(v => (v + 3) % 3).ToArray()));
    return 0;
}
catch (Exception ex) when (ex is IOException or JsonException or InvalidDataException or UnauthorizedAccessException)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}

static int[] Search(int[] best, Random rng, int budget)
{
    var timer = Stopwatch.StartNew();
    int Remaining() => budget - (int)timer.ElapsedMilliseconds;
    var target = new int[4096];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                target[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;

    var tensor = new Template("live", 3, target, best, best.Select(x => x != 0).ToArray(), true);
    int score = tensor.Verify(best, checkDomain: false);
    int initial = score, attempts = 0, solved = 0, exact = 0, unsat = 0, rounds = 0;
    while (score != 0 && Remaining() > 40)
    {
        // Keep the first pass close to the supplied mask on the larger cut starts.
        if (score <= 2 || rounds > 0)
            (best, score) = Basis.Change(best, score, rng, 3, y => tensor.Verify(y, checkDomain: false),
                allowTie: rounds > 0, signed: true);

        if (Remaining() <= 20)
            break;
        int width = score switch
        {
            1 => rng.Next(12, 33),
            <= 6 => rng.Next(5, 13),
            _ => rounds == 0 ? 4 : rng.Next(3, 8)
        };
        var patch = Patch(target, best, rng, width);
        ++rounds;
        int limit = Math.Min(Remaining(), score <= 2 ? 400 : 850);
        if (limit <= 10)
            break;
        var answer = Repair.Run(patch, limit, rng.Next(), pairs: true);
        attempts += answer.Attempts;
        solved += answer.Solved;
        var candidate = answer.Values!;
        int next = patch.Verify(candidate);
        if (next < score)
        {
            (best, score) = (candidate, next);
            continue;
        }

        // Try all 47 products together near a hit. Bound model construction
        // separately because Z3's timeout only covers the solver check.
        if (score <= 2 && Remaining() > 300)
        {
            patch = Patch(target, best, rng, rng.Next(5, 21));
            int products = 0;
            for (int i = 0; i < patch.Legs.Length; i += 3)
                products += patch.Legs[i].Length * patch.Legs[i + 1].Length * patch.Legs[i + 2].Length;
            int timeout = Math.Min(400, Remaining() - 160);
            if (products > 10000 || timeout <= 0)
                continue;
            ++exact;
            var sat = Solvers.Z3(patch, timeout, "sat");
            if (sat.Status == "UNSAT")
                ++unsat;
            if (sat.Values is { } hit)
            {
                if (patch.Verify(hit) != 0)
                    throw new InvalidDataException("SAT witness failed.");
                (best, score) = (hit, 0);
            }
        }
    }
    if (Audit.Check("live", best, 3) != score)
        throw new InvalidDataException("Matrix-unit verification failed.");
    Console.WriteLine($"errors={initial}->{score} rounds={rounds} pairs={solved}/{attempts} unsat={unsat}/{exact} ms={timer.ElapsedMilliseconds}");
    return best;
}

static Template Patch(int[] target, int[] x, Random rng, int width)
{
    var mask = x.Select(v => v != 0).ToArray();
    var current = new Template("live", 3, target, x, mask, true);
    var rows = current.Cells();
    var errors = Enumerable.Range(0, rows.Length)
        .Where(u => current.Wrong(target[u] - rows[u].Sum(q => x[q.A] * x[q.B] * x[q.C]))).ToArray();
    rng.Shuffle(errors);
    int[] terms = Enumerable.Range(0, 47).Select(t => t * 48).ToArray();
    // Limit growth on noisy starts. Prefer products missing few coordinates,
    // randomizing equal-cost choices so repeated calls open different supports.
    foreach (int u in errors.Take(32))
    {
        int a = u >> 8, b = 16 + (u >> 4 & 15), c = 32 + (u & 15);
        rng.Shuffle(terms);
        int Cost(int t) => (x[t + a] == 0 ? 1 : 0) + (x[t + b] == 0 ? 1 : 0) + (x[t + c] == 0 ? 1 : 0);
        foreach (int t in terms.Where(t => Cost(t) > 0).OrderBy(Cost).Take(width))
            mask[t + a] = mask[t + b] = mask[t + c] = true;
    }
    // Local requires at least one available coefficient per leg.
    for (int i = 0; i < mask.Length; i += 16)
        if (!mask.AsSpan(i, 16).Contains(true))
            mask[i + rng.Next(16)] = true;
    return new Template("live", 3, target, x, mask, true);
}

// For cyclically adjacent legs X,Y, replace X by X S^-1 and Y by S Y.
// This preserves tr(ABC) and can concentrate a sparse residual in fewer cells.
internal static class Basis
{
    public static (int[], int) Change(int[] x, int score, Random rng, int p, Func<int[], int> errors,
        bool allowTie = false, bool signed = false)
    {
        int[] best = x;
        int ties = 0;
        int support = x.Count(v => v != 0);
        var trial = new int[x.Length];
        for (int leg = 0; leg < 3; ++leg)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int sign = -p / 2; sign <= p / 2; sign++)
                    {
                        if (i == j || sign == 0)
                            continue;
                        x.CopyTo(trial, 0);
                        for (int t = 0; t < x.Length; t += 48)
                            for (int k = 0; k < 4; ++k)
                            {
                                int row = t + leg * 16 + k;
                                int col = t + (leg + 2) % 3 * 16 + k * 4;
                                trial[row + 4 * i] = Reduce(x[row + 4 * i] + sign * x[row + 4 * j]);
                                trial[col + j] = Reduce(x[col + j] - sign * x[col + i]);
                            }
                        int next = errors(trial);
                        if (next > score)
                            continue;
                        // Keep tied perturbations sparse for subsequent masked solves.
                        if (next == score)
                        {
                            if (!allowTie || trial.Count(v => v != 0) > support || rng.Next(++ties) != 0)
                                continue;
                        }
                        else
                            ties = 1;
                        score = next;
                        best = (int[])trial.Clone();
                    }
        return (best, score);

        int Reduce(int v)
        {
            int r = (v % p + p) % p;
            return signed && r > p / 2 ? r - p : r;
        }
    }
}
