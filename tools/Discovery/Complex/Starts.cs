static class Starts
{
    // Coefficients for a,b,c,d and e,f,g,h in row-major order.
    // Output leg is transposed, hence 11,21,12,22.
    static readonly int[][] Strassen =
    [
        [1,0,0,1,  1,0,0,1,   1,0,0,1],
        [0,0,1,1,  1,0,0,0,   0,1,0,-1],
        [1,0,0,0,  0,1,0,-1,  0,0,1,1],
        [0,0,0,1, -1,0,1,0,   1,1,0,0],
        [1,1,0,0,  0,0,0,1,  -1,0,1,0],
        [-1,0,1,0, 1,1,0,0,   0,0,0,1],
        [0,1,0,-1, 0,0,1,1,   1,0,0,0]
    ];

    public static Z[] Square()
    {
        var x = new Z[49 * 48];
        int offset = 0;
        foreach (var hi in Strassen)
            foreach (var lo in Strassen)
            {
                for (int leg = 0; leg < 3; leg++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int row = (i / 2) * 2 + j / 2, col = (i % 2) * 2 + j % 2;
                            x[offset + leg * 16 + row * 4 + col] = hi[leg * 4 + i] * lo[leg * 4 + j];
                        }
                offset += 48;
            }
        if (!Verify.Exact(x, false, 1) || Verify.Error(x) != 0)
            throw new Exception("Strassen square");
        return x;
    }
}
