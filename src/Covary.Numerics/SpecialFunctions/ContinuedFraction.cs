namespace Covary.Numerics.SpecialFunctions;

/// <summary>Works out b0 + a1 / (b1 + a2 / (b2 + a3 / (b3 + ...))), where a series converges slowly.</summary>
internal static class ContinuedFraction
{
    // a relative change smaller than this between two steps is only rounding
    private static readonly double Tolerance = 2 * Rounding.MachineEpsilon<double>();

    /// <param name="b0">The number in front.</param>
    /// <param name="term">Gives a_n and b_n, from n = 1 on. Every denominator must stay above 0.</param>
    public static double Evaluate(double b0, Func<int, (double A, double B)> term)
    {
        // the modified Lentz method. Cut off after n steps, the value is top_n / bottom_n, and both follow one rule:
        // top_n = b_n * top_(n-1) + a_n * top_(n-2)
        // for 1 + 1 / (1 + 1 / (1 + ...)) this gives 1, 2/1, 3/2, 5/3, 8/5, ..., which closes in on 1.618
        // the two soon grow too large for a double, so keep only how much each one grew in the last step
        var value = b0;
        var topGrowth = b0;
        var bottomGrowth = double.PositiveInfinity;

        double change;
        var n = 0;
        do
        {
            n++;
            var (a, b) = term(n);
            topGrowth = b + a / topGrowth;
            bottomGrowth = b + a / bottomGrowth;

            change = topGrowth / bottomGrowth;
            value *= change;
        } while (Math.Abs(change - 1) > Tolerance);

        return value;
    }
}
