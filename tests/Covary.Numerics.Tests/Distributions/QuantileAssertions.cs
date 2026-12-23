namespace Covary.Numerics.Tests.Distributions;

/// <summary>Checks the quantiles of a distribution of whole numbers.</summary>
internal static class QuantileAssertions
{
    /// <summary>
    /// The quantile of exactly the cumulative probability of a value is that value, and one that is higher by more than
    /// rounding gives the next one. The cumulative probability must grow at every value from first to last, and stay
    /// below 1.
    /// </summary>
    public static void AssertExactAtEveryStep(
        Func<int, double> cumulativeProbability, Func<double, int> quantile, int first, int last)
    {
        for (var value = first; value <= last; value++)
        {
            var cumulative = cumulativeProbability(value);

            // close to 1, the next double is already much further away than that
            var higher = Math.Max(cumulative + 1e-11 * (1 - cumulative), Math.BitIncrement(cumulative));

            Assert.Equal(value, quantile(cumulative));
            Assert.Equal(value + 1, quantile(higher));
        }
    }
}
