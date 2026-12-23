using Covary.Numerics.Calculus;

namespace Covary.Numerics.Distributions;

/// <summary>Derivatives of a log density, for the distributions that take a Dual.</summary>
internal static class LogDensities
{
    /// <summary>A log density at x with this slope. The derivative is 0 where the density is 0.</summary>
    public static Dual WithSlope(Dual x, double logDensity, double slope)
    {
        // outside the range the log is minus infinity all around, and with a derivative of 0 its Exp has the right
        // one, also as a part of a mixture
        return Dual.Chain(x, logDensity, double.IsNegativeInfinity(logDensity) ? 0 : slope);
    }

    /// <summary>The slope of log(x^power), which is flat for a power of 0, even at x = 0.</summary>
    public static double SlopeOfPower(double x, double power) => power == 0 ? 0 : power / x;
}
