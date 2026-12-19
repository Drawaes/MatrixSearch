internal static class GeneratedSide3
{
    internal static void Multiply(ReadOnlySpan<long> left, ReadOnlySpan<long> right, Span<long> output)
    {
        long leftSum9 = left[0] - left[3];
        long leftSum10 = left[4] + left[5];
        long leftSum11 = left[6] + left[8];
        long leftSum12 = left[1] + left[2];
        long leftSum13 = left[7] - leftSum10;
        long leftSum14 = leftSum9 + leftSum11;
        long rightSum9 = right[0] - right[2];
        long rightSum10 = right[4] - right[7];
        long rightSum11 = right[1] + rightSum9;
        long rightSum12 = right[5] - right[8];
        long rightSum13 = right[6] + rightSum12;
        long rightSum14 = rightSum10 + rightSum11;
        long product0 = ((-leftSum12)) * ((-right[7]));
        long product1 = ((-left[3]) + left[4] + (-left[7])) * ((-rightSum10));
        long product2 = (left[1] + (-left[3])) * (rightSum14);
        long product3 = ((-leftSum9)) * ((-rightSum9));
        long product4 = ((-left[5])) * (rightSum12);
        long product5 = (left[8] + leftSum13) * (right[7]);
        long product6 = ((-left[8])) * ((-right[2]) + right[7] + right[8]);
        long product7 = (leftSum13) * (right[5] + right[7]);
        long product8 = ((-left[7])) * ((-right[3]));
        long product9 = (left[1] + left[5]) * ((-rightSum13));
        long product10 = ((-leftSum14)) * (right[2] + (-right[6]));
        long product11 = ((-left[6])) * (right[1]);
        long product12 = (left[2] + (-left[5]) + leftSum14) * ((-right[6]));
        long product13 = ((-left[0]) + left[1]) * (rightSum11);
        long product14 = ((-left[3])) * (right[2]);
        long product15 = (left[6] + leftSum9) * (right[0] + (-right[6]));
        long product16 = (left[7]) * (right[4] + right[5]);
        long product17 = (leftSum12) * ((-right[6]) + right[8]);
        long product18 = ((-leftSum11)) * (right[2]);
        long product19 = ((-left[1])) * ((-right[3]) + rightSum13 + (-rightSum14));
        long product20 = ((-left[1]) + left[4]) * (right[3]);
        long product21 = ((-leftSum10)) * ((-right[5]));
        long product22 = (left[3]) * (right[1] + rightSum10);
        long outputSum23 = product4 - product14;
        long outputSum24 = product2 + product22;
        long outputSum25 = product7 + product21;
        long outputSum26 = product9 - outputSum23;
        long outputSum27 = product10 - product18;
        long outputSum28 = product3 - outputSum24;
        long outputSum29 = product5 - outputSum25;
        long outputSum30 = product12 + outputSum26;
        long outputSum31 = outputSum27 + outputSum30;
        output[0] = product19 + outputSum28 + (-outputSum31);
        output[1] = product0 + (-product13) + (-outputSum28);
        output[2] = product17 + (-outputSum31);
        output[3] = product19 + product20 + (-outputSum24) + (-outputSum26);
        output[4] = (-product1) + product16 + product22 + (-outputSum25);
        output[5] = product21 + outputSum23;
        output[6] = (-product3) + product8 + product15 + outputSum27;
        output[7] = (-product11) + product16 + outputSum29;
        output[8] = (-product6) + (-product18) + (-outputSum29);
    }
}
