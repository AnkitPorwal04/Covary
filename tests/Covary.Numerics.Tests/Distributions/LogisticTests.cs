using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class LogisticTests
{
    [Fact]
    public void Members_WhenScaleIsTwo_MatchHandWorkedValues()
    {
        var logistic = new Logistic(mean: 1, scale: 2);

        // odds of 3 to 1 are a probability of 3/4, and lie log(3) scales above the mean
        // the density there is 3/4 * 1/4 / 2
        var x = 1 + 2 * Math.Log(3);
        Assert.Equal(0.75, logistic.CumulativeProbability(x), 1e-15);
        Assert.Equal(0.25, logistic.ProbabilityAbove(x), 1e-15);
        Assert.Equal(3 / 32.0, logistic.Density(x), 1e-15);
        Assert.Equal(Math.Log(3 / 32.0), logistic.LogDensity(x), 1e-14);
        Assert.Equal(x, logistic.Quantile(0.75), 1e-15);

        Assert.Equal(1, logistic.Mean);
        Assert.Equal(4 * Math.PI * Math.PI / 3, logistic.Variance, 1e-14);
        Assert.Equal(2 * Math.PI / Math.Sqrt(3), logistic.StandardDeviation, 1e-14);
    }

    [Fact]
    public void CumulativeProbability_WhenRatingsDiffer_IsTheExpectedScoreInChess()
    {
        // Elo: a player rated 400 points higher has odds of 10 to 1, so the scale is 400 / log(10)
        var elo = new Logistic(mean: 0, scale: 400 / Math.Log(10));

        Assert.Equal(10 / 11.0, elo.CumulativeProbability(400), 1e-15);
        Assert.Equal(1 / 11.0, elo.CumulativeProbability(-400), 1e-15);
    }

    [Fact]
    public void Members_WhenComparedWithHighPrecisionValues_Agree()
    {
        // from mpmath, to 40 digits
        var standard = new Logistic(0, 1);

        Assert.Equal(0.880797077977882444, standard.CumulativeProbability(2), 1e-15);
        Assert.Equal(1.92874984796391778e-22, standard.ProbabilityAbove(50), 1e-35);
        Assert.Equal(0.104993585403506517, standard.Density(-2), 1e-15);
        Assert.Equal(-1000, standard.LogDensity(1000));
    }

    [Fact]
    public void DensityAndProbabilities_WhenGivenNaNOrInfinity_ReturnNaNOrTheLimit()
    {
        var logistic = new Logistic(mean: 1, scale: 2);

        Assert.Equal(double.NaN, logistic.Density(double.NaN));
        Assert.Equal(double.NaN, logistic.CumulativeProbability(double.NaN));
        Assert.Equal(0, logistic.Density(double.NegativeInfinity));
        Assert.Equal(0, logistic.ProbabilityAbove(double.PositiveInfinity));
        Assert.Equal(1, logistic.ProbabilityAbove(double.NegativeInfinity));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability()
    {
        const int Count = 100_000;
        var logistic = new Logistic(mean: 1, scale: 2);

        var draws = logistic.Sample(new Random(1), Count);

        AssertMean(logistic.Mean, draws.Mean(), logistic.Variance, Count);
        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = logistic.Quantile(share);
            AssertShare(share, draws.Count(draw => draw <= x), Count);
        }
    }

    [Fact]
    public void Sample_WhenRandomIsAtAnEnd_IsFinite()
    {
        Assert.True(double.IsFinite(new Logistic(mean: 1, scale: 2).Sample(new FixedRandom(0))));
        Assert.True(double.IsFinite(new Logistic(mean: 1, scale: 2).Sample(new FixedRandom(FixedRandom.Largest))));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenScaleIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double scale)
    {
        Assert.Throws<ArgumentOutOfRangeException>("scale", () => new Logistic(0, scale));
    }

    [Fact]
    public void Constructor_WhenMeanIsNotFinite_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("mean", () => new Logistic(double.NaN, 1));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsOutOfRange_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Logistic(0, 1).Quantile(probability));
    }
}
