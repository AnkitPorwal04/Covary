using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class LogNormalTests
{
    private static readonly LogNormal Skewed = new(Normal.FromStandardDeviation(0, 0.5));

    [Fact]
    public void Members_WhenLogIsStandardNormal_MatchHandWorkedValues()
    {
        var logNormal = new LogNormal(Normal.FromStandardDeviation(0, 1));

        Assert.Equal(Math.Exp(0.5), logNormal.Mean, 1e-15);
        Assert.Equal(Math.E * (Math.E - 1), logNormal.Variance, 1e-14);
        Assert.Equal(Math.Sqrt(Math.E * (Math.E - 1)), logNormal.StandardDeviation, 1e-14);

        // the log of 1 is the mean of the log, so half of the values are below 1, and the density is that of the log
        Assert.Equal(1 / Math.Sqrt(2 * Math.PI), logNormal.Density(1), 1e-15);
        Assert.Equal(0.5, logNormal.CumulativeProbability(1));
        Assert.Equal(1, logNormal.Quantile(0.5));

        // e^2 is 2 standard deviations above it
        Assert.Equal(0.0227501319481792072, logNormal.ProbabilityAbove(Math.E * Math.E), 1e-15);
    }

    [Fact]
    public void Fit_WhenGivenWorkedExample_FitsANormalToTheLogs()
    {
        // the logs are 0, 2 and 4, with a mean of 2 and a variance of (4 + 0 + 4) / 3
        var fitted = LogNormal.Fit([1, Math.Exp(2), Math.Exp(4)]);

        Assert.Equal(2, fitted.Log.Mean, 1e-15);
        Assert.Equal(8 / 3.0, fitted.Log.Variance, 1e-15);
    }

    [Fact]
    public void Fit_WhenThereIsNoLogNormal_Throws()
    {
        var zero = Assert.Throws<ArgumentException>("values", () => LogNormal.Fit([1, 0]));
        Assert.StartsWith("values[1] is 0, but must be above 0", zero.Message);

        // the logs of 1 and its neighbour are 0 and 2e-16, which is only rounding
        Assert.Throws<CalculationException>(() => LogNormal.Fit([1, Math.BitIncrement(1.0)]));
    }

    [Fact]
    public void Members_WhenComparedWithHighPrecisionValues_Agree()
    {
        // from mpmath, to 40 digits
        Assert.Equal(1.13314845306682632, Skewed.Mean, 1e-15);
        Assert.Equal(0.364695854012386663, Skewed.Variance, 1e-15);
        Assert.Equal(0.382869771988592772, Skewed.Density(1.5), 1e-15);
        Assert.Equal(1.02746053902042209e-43, Skewed.CumulativeProbability(1e-3), 1e-55);
        Assert.Equal(1.62546210501687975e-20, Skewed.ProbabilityAbove(100), 1e-32);
        Assert.Equal(2.2760166085143175, Skewed.Quantile(0.95), 1e-14);
    }

    [Fact]
    public void Constructor_WhenLogComesFromAMeanAndADeviation_GivesThemBack()
    {
        // the formulas in the remarks, for incomes with a mean of 30 and a standard deviation of 15
        var variance = Math.Log(1 + 0.5 * 0.5);
        var income = new LogNormal(Normal.FromVariance(Math.Log(30) - variance / 2, variance));

        Assert.Equal(30, income.Mean, 1e-13);
        Assert.Equal(15, income.StandardDeviation, 1e-13);
    }

    [Fact]
    public void Variance_WhenLogBarelyVaries_KeepsItsDigits()
    {
        // for a small variance v, exp(v) - 1 is about v, but as written it is 0
        Assert.Equal(1e-20, new LogNormal(Normal.FromVariance(0, 1e-20)).Variance, 1e-34);
    }

    [Fact]
    public void DensityAndProbabilities_WhenOutsideTheRange_StopAtTheEnds()
    {
        Assert.Equal(0, Skewed.Density(0));
        Assert.Equal(0, Skewed.Density(-1));
        Assert.Equal(double.NegativeInfinity, Skewed.LogDensity(-1));
        Assert.Equal(0, Skewed.CumulativeProbability(-1));
        Assert.Equal(1, Skewed.ProbabilityAbove(-1));
        Assert.Equal(0, Skewed.Quantile(0));
        Assert.Equal(0, Skewed.Density(double.PositiveInfinity));
        Assert.Equal(double.NaN, Skewed.Density(double.NaN));
        Assert.Equal(double.NaN, Skewed.CumulativeProbability(double.NaN));
    }

    [Fact]
    public void Members_WhenVarianceIsZero_DescribeASingleValue()
    {
        var always = new LogNormal(Normal.FromVariance(0, 0));

        Assert.Equal(1, always.Mean);
        Assert.Equal(0, always.Variance);
        Assert.Equal(1, always.Sample(new Random(1)));
        Assert.Throws<CalculationException>(() => always.Density(1));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability()
    {
        const int Count = 100_000;
        var draws = Skewed.Sample(new Random(1), Count);

        AssertMean(Skewed.Mean, draws.Mean(), Skewed.Variance, Count);
        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = Skewed.Quantile(share);
            AssertShare(share, draws.Count(draw => draw <= x), Count);
        }
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => Skewed.Quantile(probability));
    }

    [Fact]
    public void LogNormal_WhenLogIsNull_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>("log", () => new LogNormal(null!));
    }
}
