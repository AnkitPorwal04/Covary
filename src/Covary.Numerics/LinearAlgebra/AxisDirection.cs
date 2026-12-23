using System.Numerics;
using System.Numerics.Tensors;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// Chooses which way an axis points. An eigenvector or singular vector stays one if it is turned around, so without a
/// rule rounding would decide.
/// </summary>
internal static class AxisDirection
{
    /// <summary>
    /// The 1 or -1 to multiply an axis by, so that its largest entry is positive, or the first of them if several are
    /// within 1%.
    /// </summary>
    public static T FixedSign<T>(ReadOnlySpan<T> axis) where T : IFloatingPointIeee754<T>
    {
        // rounding would decide which entry of [1, -1] is the largest, so use the first one within 1% of it
        var nearlyLargest = T.CreateChecked(0.99) * T.Abs(TensorPrimitives.MaxMagnitude(axis));
        var first = axis.ToArray().First(entry => T.Abs(entry) >= nearlyLargest);

        return first < T.Zero ? T.NegativeOne : T.One;
    }

    /// <summary>FixedSign for a complex axis: the number of length 1 that makes the entry real and positive.</summary>
    public static Complex FixedPhase(ReadOnlySpan<Complex> axis)
    {
        // conj(z) * z = |z|^2, so multiplying by conj(z) / |z| turns z into |z|
        var entries = axis.ToArray();
        var nearlyLargest = 0.99 * entries.Max(entry => entry.Magnitude);
        var first = entries.First(entry => entry.Magnitude >= nearlyLargest);

        return Complex.Conjugate(first) / first.Magnitude;
    }
}
