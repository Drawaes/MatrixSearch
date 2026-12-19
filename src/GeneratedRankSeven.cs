internal static class GeneratedRankSeven
{
    internal static void Multiply(ReadOnlySpan<long> left, ReadOnlySpan<long> right, Span<long> output)
    {
        long product0 = (left[0] + left[3]) * (right[0] + right[3]);
        long product1 = (left[0]) * (right[1] + right[3]);
        long product2 = (left[1] + left[3]) * (right[2] + (-right[3]));
        long product3 = (left[2] + (-left[3])) * (right[0]);
        long product4 = ((-left[0]) + left[1]) * (right[3]);
        long product5 = ((-left[3])) * (right[0] + right[2]);
        long product6 = ((-left[0]) + (-left[2])) * (right[0] + (-right[1]));
        output[0] = product0 + product2 + product4 + product5;
        output[1] = product1 + product4;
        output[2] = product3 + (-product5);
        output[3] = product0 + (-product1) + product3 + product6;
    }
}
