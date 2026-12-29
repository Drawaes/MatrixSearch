internal static class OrbitBasis
{
    private sealed record Basis(int[] Rows, int[][] Dual, int Determinant);
    internal record Result(DyadicTerm[] Terms, int[][][] Bases, int LibrarySize, long TriplesScored, int Nonzeros);

    private static readonly int[][] Vectors = Enumerable.Range(0, 81)
        .Select(code => new[] { code % 3 - 1, code / 3 % 3 - 1, code / 9 % 3 - 1, code / 27 - 1 })
        .Where(row => row.FirstOrDefault(value => value != 0) == 1).ToArray();

    private static readonly Basis[] Library = Build();

    private static Basis[] Build()
    {
        List<Basis> bases = [];
        int[] rows = new int[4];
        void Extend(int depth, int start)
        {
            if (depth < 4)
            {
                for (int next = start; next < Vectors.Length; next++)
                {
                    rows[depth] = next;
                    Extend(depth + 1, next + 1);
                }
                return;
            }
            int[][] matrix = rows.Select(index => Vectors[index]).ToArray();
            if (matrix.Sum(row => row.Count(value => value != 0)) > 8 &&
                matrix.Any(left => matrix.Any(right => left != right && Dot(left, right) != 0)))
                return;
            int[][] dual = new int[4][];
            for (int row = 0; row < 4; row++)
            {
                dual[row] = new int[4];
                for (int column = 0; column < 4; column++)
                {
                    int[] minor = matrix.Where((_, index) => index != row)
                        .SelectMany(line => line.Where((_, index) => index != column)).ToArray();
                    int determinant = minor[0] * (minor[4] * minor[8] - minor[5] * minor[7])
                        - minor[1] * (minor[3] * minor[8] - minor[5] * minor[6])
                        + minor[2] * (minor[3] * minor[7] - minor[4] * minor[6]);
                    dual[row][column] = ((row + column) % 2 == 0 ? 1 : -1) * determinant;
                }
            }
            int divisor = Dot(matrix[0], dual[0]);
            if (Math.Abs(divisor) is not (1 or 2 or 4 or 8 or 16))
                return;
            for (int row = 0; row < 4; row++)
                for (int column = 0; column < 4; column++)
                    if (Dot(matrix[row], dual[column]) != (row == column ? divisor : 0))
                        throw new InvalidOperationException("Invalid dual basis");
            bases.Add(new((int[])rows.Clone(), dual, divisor));
        }
        Extend(0, 0);
        return bases.ToArray();
    }

    private static int Dot(int[] left, int[] right) =>
        left[0] * right[0] + left[1] * right[1] + left[2] * right[2] + left[3] * right[3];

    private static int Entry(int[] left, int[] matrix, int[] right)
    {
        int sum = 0;
        for (int row = 0; row < 4; row++)
            for (int column = 0; column < 4; column++)
                sum += left[row] * matrix[4 * row + column] * right[column];
        return sum;
    }

    private static int[] Transform(int[] factor, Basis left, Basis right)
    {
        int[] result = new int[16];
        for (int index = 0; index < 16; index++)
        {
            int value = Entry(Vectors[left.Rows[index / 4]], factor, right.Dual[index % 4]);
            if (value % right.Determinant != 0)
                throw new InvalidOperationException("Basis exceeds dyadic grid");
            result[index] = value / right.Determinant;
        }
        return result;
    }

    private static DyadicTerm Normalize(DyadicTerm term)
    {
        static int Shift(int value, int exponent) => exponent < 0 ? value >> -exponent : value << exponent;
        int[] best = new int[3];
        int minimum = int.MaxValue;
        for (int left = -6; left <= 6; left++)
            for (int right = -6; right <= 6; right++)
            {
                int[] shifts = [left, right, -left - right];
                int cost = 0;
                for (int leg = 0; leg < 3 && cost < minimum; leg++)
                    foreach (int value in term.Factor(leg))
                    {
                        int adjusted = Math.Abs(Shift(value, shifts[leg]));
                        if (adjusted > 1024 || adjusted % 64 != 0 || Shift(adjusted, -shifts[leg]) != Math.Abs(value))
                        {
                            cost = int.MaxValue;
                            break;
                        }
                        if (adjusted != 0 && adjusted != 512)
                            cost++;
                    }
                if (cost < minimum)
                {
                    minimum = cost;
                    best = shifts;
                }
            }
        int[] Scaled(int leg) => term.Factor(leg).Select(value => Shift(value, best[leg])).ToArray();
        return new(Scaled(0), Scaled(1), Scaled(2));
    }

    private static ushort[] Costs(DyadicTerm[] terms, int leg)
    {
        int count = Library.Length;
        ushort[] costs = new ushort[count * count];
        Parallel.For(0, count, column =>
        {
            Span<int> subtotals = stackalloc int[40];
            subtotals.Clear();
            for (int index = 0; index < Vectors.Length; index++)
                foreach (int[] dual in Library[column].Dual)
                    foreach (DyadicTerm term in terms)
                        if (Entry(Vectors[index], term.Factor(leg), dual) != 0)
                            subtotals[index]++;
            for (int row = 0; row < count; row++)
            {
                int[] indices = Library[row].Rows;
                costs[row * count + column] = (ushort)(subtotals[indices[0]] + subtotals[indices[1]] + subtotals[indices[2]] + subtotals[indices[3]]);
            }
        });
        return costs;
    }

    internal static Result Minimize(DyadicTerm[] input)
    {
        int count = Library.Length;
        ushort[] first = Costs(input, 0), second = Costs(input, 1), third = Costs(input, 2);
        int[] lowerSecond = new int[count], lowerThird = new int[count];
        for (int middle = 0; middle < count; middle++)
        {
            lowerSecond[middle] = int.MaxValue;
            lowerThird[middle] = int.MaxValue;
            for (int end = 0; end < count; end++)
            {
                lowerSecond[middle] = Math.Min(lowerSecond[middle], second[middle * count + end]);
                lowerThird[middle] = Math.Min(lowerThird[middle], third[end * count + middle]);
            }
        }
        long scored = 0;
        int best = int.MaxValue;
        Basis[] winner = [];
        for (int start = 0; start < count; start++)
            for (int middle = 0; middle < count; middle++)
            {
                int prefix = first[start * count + middle];
                if (prefix + lowerSecond[middle] + lowerThird[start] >= best)
                    continue;
                scored += count;
                for (int end = 0; end < count; end++)
                {
                    int cost = prefix + second[middle * count + end] + third[end * count + start];
                    if (cost >= best)
                        continue;
                    best = cost;
                    winner = [Library[start], Library[middle], Library[end]];
                }
            }
        DyadicTerm[] terms = input.Select(term => Normalize(new(Transform(term.U, winner[0], winner[1]),
            Transform(term.V, winner[1], winner[2]), Transform(term.W, winner[2], winner[0])))).ToArray();
        DyadicRules.Check(terms, 4);
        if (DyadicGpu.Pack(terms).Count(value => value != 0) != best)
            throw new InvalidOperationException("Incorrect basis score");
        return new(terms, winner.Select(basis => basis.Rows.Select(index => Vectors[index]).ToArray()).ToArray(), count, scored, best);
    }
}
