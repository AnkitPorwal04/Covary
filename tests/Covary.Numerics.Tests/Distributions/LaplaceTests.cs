using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class LaplaceTests
{
    [Fact]
    public void Members_WhenScaleIsTwo_MatchHandWorkedValues()
    {
        var errors = new Laplace(mean: 1, scale: 2);

        // 5 is 2 scales above the mean, with exp(-2) / 2 above it, and the peak is 1 / (2 * 2) high
        Assert.Equal(Math.Exp(-2) / 2, errors.ProbabilityAbove(5), 1e-16);
        Assert.Equal(Math.Exp(-2) / 2, errors.CumulativeProbability(-3), 1e-16);
        Assert.Equal(1 - Math.Exp(-2) / 2, errors.CumulativeProbability(5), 1e-15);
        Assert.Equal(0.25, errors.Density(1), 1e-16);
        Assert.Equal(0.25 * Math.Exp(-2), errors.Density(5), 1e-16);
        Assert.Equal(-2 - Math.Log(4), errors.LogDensity(-3), 1e-15);

        Assert.Equal(1, errors.Mean);
        Assert.Equal(8, errors.Variance);
        Assert.Equal(Math.Sqrt(8), errors.StandardDeviation);

        // half of the errors are within log(2) scales of the mean
        Assert.Equal(1 + 2 * Math.Log(2), errors.Quantile(0.75), 1e-15);
        Assert.Equal(1 - 2 * Math.Log(2), errors.Quantile(0.25), 1e-15);
        Assert.Equal(1, errors.Quantile(0.5));
    }

    [Fact]
    public void Fit_WhenGivenWorkedExample_IsTheMedianAndTheAverageDistanceFromIt()
    {
        // the median is 3, and the distances from it are 2, 1, 0, 1 and 96. The mean is 22
        Assert.Equal(new Laplace(3, 20), Laplace.Fit([1, 2, 3, 4, 99]));
    }

    [Fact]
    public void ProbabilityAbove_WhenFarFromTheMean_KeepsItsDigits()
    {
        Assert.Equal(Math.Exp(-50) / 2, new Laplace(0, 1).ProbabilityAbove(50), 1e-36);
        Assert.Equal(-1000 - Math.Log(2), new Laplace(0, 1).LogDensity(1000), 1e-12);
    }

    [Fact]
    public void DensityAndProbabilities_WhenGivenNaNOrInfinity_ReturnNaNOrTheLimit()
    {
        var errors = new Laplace(mean: 1, scale: 2);

        Assert.Equal(double.NaN, errors.Density(double.NaN));
        Assert.Equal(double.NaN, errors.CumulativeProbability(double.NaN));
        Assert.Equal(0, errors.Density(double.NegativeInfinity));
        Assert.Equal(0, errors.ProbabilityAbove(double.PositiveInfinity));
        Assert.Equal(1, errors.ProbabilityAbove(double.NegativeInfinity));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability()
    {
        const int Count = 100_000;
        var errors = new Laplace(mean: 1, scale: 2);

        var draws = errors.Sample(new Random(1), Count);

        AssertMean(errors.Mean, draws.Mean(), errors.Variance, Count);
        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = errors.Quantile(share);
            AssertShare(share, draws.Count(draw => draw <= x), Count);
        }
    }

    [Fact]
    public void Sample_WhenRandomIsAtAnEnd_IsFinite()
    {
        Assert.True(double.IsFinite(new Laplace(mean: 1, scale: 2).Sample(new FixedRandom(0))));
        Assert.True(double.IsFinite(new Laplace(mean: 1, scale: 2).Sample(new FixedRandom(FixedRandom.Largest))));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenScaleIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double scale)
    {
        Assert.Throws<ArgumentOutOfRangeException>("scale", () => new Laplace(0, scale));
    }

    [Fact]
    public void Constructor_WhenMeanIsNotFinite_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("mean", () => new Laplace(double.NaN, 1));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsOutOfRange_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Laplace(0, 1).Quantile(probability));
    }
}
