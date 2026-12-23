using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>Checks many draws against what their distribution predicts.</summary>
internal static class SamplingAssertions
{
    /// <summary>
    /// The mean of n draws has standard error root(variance / n). This allows 5 of them, which a correct sampler
    /// exceeds about once in a million seeds.
    /// </summary>
    public static void AssertMean(double expected, double actual, double variance, int count)
    {
        Assert.Equal(expected, actual, 5 * Math.Sqrt(variance / count));
    }

    /// <summary>
    /// Checks how often something happened. A share is the mean of draws that are 1 or 0, and with a probability p
    /// those have variance p * (1 - p).
    /// </summary>
    public static void AssertShare(double probability, int hits, int count)
    {
        AssertMean(probability, hits / (double)count, probability * (1 - probability), count);
    }

    /// <summary>Checks the mean of each value, and the covariance of each two.</summary>
    public static void AssertMeanAndCovariance(
        Vector<double> mean, Matrix<double> covariance, Vector<double>[] draws)
    {
        for (var i = 0; i < mean.Length; i++)
        {
            AssertMean(mean[i], draws.Average(draw => draw[i]), covariance[i, i], draws.Length);

            for (var j = 0; j <= i; j++)
            {
                // a covariance is a mean of products. For normal values, and nearly so for others with light tails,
                // those have a variance of c_{i,i} * c_{j,j} + c_{i,j}^2
                var c = covariance[i, j];
                var average = draws.Average(draw => (draw[i] - mean[i]) * (draw[j] - mean[j]));
                AssertMean(c, average, covariance[i, i] * covariance[j, j] + c * c, draws.Length);
            }
        }
    }

    /// <summary>A correct sampler fails this for about one seed in a thousand.</summary>
    public static void AssertComesFrom(IContinuousDistribution distribution, double[] draws)
    {
        var pValue = HypothesisTest.KolmogorovSmirnov(draws, distribution.CumulativeProbability).PValue;

        Assert.True(pValue > 0.001, $"The draws do not look like {distribution}: p = {pValue}");
    }

    /// <summary>
    /// Under the null hypothesis a p-value is 0.05 or less in 5% of samples, and the same goes for every other level.
    /// </summary>
    public static void AssertShareBelowEachLevel(double[] pValues)
    {
        foreach (var level in new[] { 0.01, 0.05, 0.5, 0.9 })
        {
            AssertShare(level, pValues.Count(pValue => pValue <= level), pValues.Length);
        }
    }
}
