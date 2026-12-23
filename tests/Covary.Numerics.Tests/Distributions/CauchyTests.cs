using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class CauchyTests
{
    [Fact]
    public void Members_WhenScaleIsTwo_MatchHandWorkedValues()
    {
        var cauchy = new Cauchy(median: 1, scale: 2);

        // atan(1) = pi / 4, so a quarter lies between the median and one scale above it, where 1 + z^2 is 2
        Assert.Equal(0.75, cauchy.CumulativeProbability(3), 1e-15);
        Assert.Equal(0.25, cauchy.ProbabilityAbove(3), 1e-15);
        Assert.Equal(1 / (4 * Math.PI), cauchy.Density(3), 1e-15);
        Assert.Equal(-Math.Log(4 * Math.PI), cauchy.LogDensity(3), 1e-15);
        Assert.Equal(3, cauchy.Quantile(0.75), 1e-15);
        Assert.Equal(1, cauchy.Quantile(0.5));
    }

    [Fact]
    public void Sample_WhenAveraged_IsAsWildAsOneDraw()
    {
        // the average of any number of standard Cauchy values is a standard Cauchy as well
        // so half of the averages are beyond -1 and 1. For a standard normal they would all be within 0.05
        const int Averages = 200;
        var random = new Random(1);
        var cauchy = new Cauchy(median: 0, scale: 1);

        var averages = Enumerable.Range(0, Averages).Select(_ => cauchy.Sample(random, 10_000).Mean()).ToArray();

        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = cauchy.Quantile(share);
            AssertShare(share, averages.Count(average => average <= x), Averages);
        }
    }

    [Fact]
    public void Members_WhenThereIsNoMean_AgreeWithAStudentTWithOneDegreeOfFreedom()
    {
        var cauchy = new Cauchy(median: 3, scale: 2);
        var studentT = new StudentT(1, median: 3, scale: 2);

        Assert.Equal(studentT.Mean, cauchy.Mean);
        Assert.Equal(studentT.Variance, cauchy.Variance);
        Assert.Equal(studentT.StandardDeviation, cauchy.StandardDeviation);
        foreach (var x in new[] { -1e6, -3, 0.2, 40 })
        {
            Assert.Equal(1, studentT.CumulativeProbability(x) / cauchy.CumulativeProbability(x), 1e-12);
            Assert.Equal(studentT.LogDensity(x), cauchy.LogDensity(x), 1e-12);
        }
    }

    [Fact]
    public void Members_WhenComparedWithHighPrecisionValues_Agree()
    {
        // from mpmath, to 60 digits
        var standard = new Cauchy(0, 1);

        Assert.Equal(0.852416382349566726, standard.CumulativeProbability(2), 1e-15);
        Assert.Equal(3.18309886183790672e-11, standard.CumulativeProbability(-1e10), 1e-25);
        Assert.Equal(3.18309886183790681e-201, standard.ProbabilityAbove(1e200), 1e-215);
        Assert.Equal(-922.178767083467674, standard.LogDensity(1e200), 1e-12);
        Assert.Equal(12.7062047361746933, standard.Quantile(0.975), 1e-13);
        Assert.Equal(-318309886183790.647, standard.Quantile(1e-15), 1.0);
    }

    [Fact]
    public void DensityAndProbabilities_WhenGivenNaNOrInfinity_ReturnNaNOrTheLimit()
    {
        var cauchy = new Cauchy(median: 1, scale: 2);

        Assert.Equal(double.NaN, cauchy.Density(double.NaN));
        Assert.Equal(double.NaN, cauchy.CumulativeProbability(double.NaN));
        Assert.Equal(0, cauchy.Density(double.NegativeInfinity));
        Assert.Equal(0, cauchy.ProbabilityAbove(double.PositiveInfinity));
        Assert.Equal(1, cauchy.ProbabilityAbove(double.NegativeInfinity));
    }

    [Fact]
    public void Sample_WhenRandomIsAtAnEnd_IsFinite()
    {
        Assert.True(double.IsFinite(new Cauchy(median: 1, scale: 2).Sample(new FixedRandom(0))));
        Assert.True(double.IsFinite(new Cauchy(median: 1, scale: 2).Sample(new FixedRandom(FixedRandom.Largest))));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenScaleIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double scale)
    {
        Assert.Throws<ArgumentOutOfRangeException>("scale", () => new Cauchy(0, scale));
    }

    [Fact]
    public void Constructor_WhenMedianIsNotFinite_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("median", () => new Cauchy(double.NaN, 1));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsOutOfRange_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Cauchy(0, 1).Quantile(probability));
    }
}
