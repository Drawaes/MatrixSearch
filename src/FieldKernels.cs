using System.Runtime.InteropServices;

namespace MatrixMath;

internal static unsafe partial class FieldKernels
{
    [LibraryImport("matrix_field", EntryPoint = "field_modes_timed")]
    internal static partial int FieldModes(int prime, int rows, int cols, int sides, int trials, int passes,
        uint seed, int* offsets, int* terms, byte* rhs, byte* delta, int* scores, out float ms);
}
