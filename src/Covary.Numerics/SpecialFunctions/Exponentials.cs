namespace Covary.Numerics.SpecialFunctions;

/// <summary>Adds numbers that are too large or too small for a double, and are known by their logs.</summary>
internal static class Exponentials
{
    /// <summary>log(e^a + e^b).</summary>
    public static double LogOfSum(double a, double b) =>
        Math.Max(a, b) + Math.Log(1 + Math.Exp(-Math.Abs(a - b)));
}
