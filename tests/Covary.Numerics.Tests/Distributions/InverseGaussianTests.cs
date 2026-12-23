using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class InverseGaussianTests
{
    [Fact]
    public void Members_WhenXIsTheMean_MatchHandWorkedValues()
    {
        // at the mean the exponent is 0, which leaves root(shape / (2 * pi * x^3))
        var arrival = new InverseGaussian(mean: 2, shape: 16);

        Assert.Equal(1 / Math.Sqrt(Math.PI), arrival.Density(2), 1e-15);
        Assert.Equal(-0.5 * Math.Log(Math.PI), arrival.LogDensity(2), 1e-15);

        // mean^3 / shape
        Assert.Equal(2, arrival.Mean);
        Assert.Equal(0.5, arrival.Variance, 1e-15);
        Assert.Equal(Math.Sqrt(0.5), arrival.StandardDeviation, 1e-15);
    }

    [Theory]
    [InlineData(2, 3, 1.5, 0.495690124841629482, 0.504309875158370518, -1.04033005103286447)]
    [InlineData(2, 3, 0.01, 1.47094071670475536e-66, 1, -141.965627109888478)]
    [InlineData(2, 3, 500, 1, 2.71314022674810996e-85, -195.694544536503906)]
    [InlineData(1, 1000, 1.5, 1, 1.58009415694436344e-38, -81.4065918892091841)] // exp(2 * shape / mean) overflows
    [InlineData(1, 1000, 0.6, 3.78088944829879666e-60, 1, -130.032155791397971)]
    [InlineData(1, 0.01, 0.001, 0.0015811280110378216, 0.998418871988962178, 2.15010429227448713)]
    [InlineData(1, 0.01, 1000, 0.999998639760656744, 1.36023934325630619e-6, -18.5731615446719241)]
    public void Members_WhenComparedWithHighPrecisionValues_Agree(
        double mean, double shape, double x, double below, double above, double logDensity)
    {
        // from Python's mpmath, with 90 digits. SciPy agrees for invgauss(mean / shape, scale=shape)
        var arrival = new InverseGaussian(mean, shape);

        Assert.Equal(1, arrival.CumulativeProbability(x) / below, 1e-12);
        Assert.Equal(1, arrival.ProbabilityAbove(x) / above, 1e-11);
        Assert.Equal(logDensity, arrival.LogDensity(x), 1e-14 * Math.Abs(logDensity));
    }

    [Fact]
    public void Members_WhenTheUnitsChange_GiveTheSameProbabilities()
    {
        var hours = new InverseGaussian(mean: 2, shape: 3);
        var seconds = new InverseGaussian(mean: 7200, shape: 10800);

        foreach (var x in new[] { 0.1, 2, 9 })
        {
            Assert.Equal(1, seconds.CumulativeProbability(3600 * x) / hours.CumulativeProbability(x), 1e-13);
            Assert.Equal(1, seconds.ProbabilityAbove(3600 * x) / hours.ProbabilityAbove(x), 1e-13);
            Assert.Equal(hours.LogDensity(x) - Math.Log(3600), seconds.LogDensity(3600 * x), 1e-13);
        }
    }

    [Theory]
    [InlineData(3.194732031329288e-294)]
    [InlineData(1e-20)]
    [InlineData(0.3)]
    [InlineData(0.999999)]
    public void Quantile_WhenTheMeanIsLarge_UndoesTheProbability(double probability)
    {
        // for the first one the density itself has only a few digits left as a double
        var arrival = new InverseGaussian(mean: 2.9081730870608024e34, shape: 1.2632801386554894e36);

        Assert.Equal(1, arrival.CumulativeProbability(arrival.Quantile(probability)) / probability, 1e-11);
    }

    [Fact]
    public void Fit_WhenGivenWorkedExample_MatchesTheFormulas()
    {
        // the mean is 7/3, and 1 / shape is the mean of 1 / x less 1 / mean: 7/12 - 3/7 = 13/84
        var fitted = InverseGaussian.Fit([1, 2, 4]);

        Assert.Equal(7 / 3.0, fitted.Mean, 1e-15);
        Assert.Equal(84 / 13.0, fitted.Shape, 1e-14);
    }

    [Fact]
    public void Fit_WhenAValueIsZero_SaysWhichOne()
    {
        var zero = Assert.Throws<ArgumentException>("values", () => InverseGaussian.Fit([1, 0]));

        Assert.StartsWith("values[1] is 0", zero.Message);
    }

    [Fact]
    public void CumulativeProbability_OfAWalkWithADrift_MatchesTheShareThatArrived()
    {
        // steps of 0.01 hours, a drift of 1 and a variance of 4 per hour, and a line at 3. So the mean is 3 / 1 and
        // the shape 3^2 / 4. A walk can cross the line and come back between two steps, which moves the line by about
        // 0.5826 standard deviations of a step (Chernoff, 1965)
        const int Walks = 10_000;
        const double Step = 0.01;
        var deviation = 2 * Math.Sqrt(Step);
        var random = new Random(1);
        var step = Normal.FromStandardDeviation(1 * Step, deviation);
        var line = 3 - 0.5826 * deviation;

        var arrived = 0;
        for (var walk = 0; walk < Walks; walk++)
        {
            var position = 0.0;
            for (var i = 0; i < 200 && position < line; i++) position += step.Sample(random);
            if (position >= line) arrived++;
        }

        // within 200 steps, which is 2 hours
        AssertShare(new InverseGaussian(3, 9 / 4.0).CumulativeProbability(2), arrived, Walks);
    }

    [Theory]
    [InlineData(1, 0.05)]
    [InlineData(3, 10)]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability(double mean, double shape)
    {
        const int Count = 100_000;
        var arrival = new InverseGaussian(mean, shape);

        var draws = arrival.Sample(new Random(1), Count);

        AssertMean(arrival.Mean, draws.Mean(), arrival.Variance, Count);
        AssertComesFrom(arrival, draws);
    }

    [Fact]
    public void Members_WhenOutsideTheRange_StopAtTheEnds()
    {
        var arrival = new InverseGaussian(2, 3);

        Assert.Equal(0, arrival.Density(0));
        Assert.Equal(double.NegativeInfinity, arrival.LogDensity(-1));
        Assert.Equal(0, arrival.CumulativeProbability(-1));
        Assert.Equal(1, arrival.ProbabilityAbove(0));
        Assert.Equal(0, arrival.Quantile(0));
        Assert.Equal(0, arrival.Density(double.PositiveInfinity));
        Assert.Equal(1, arrival.CumulativeProbability(double.PositiveInfinity));
        Assert.Equal(double.NaN, arrival.Density(double.NaN));
        Assert.Equal(double.NaN, arrival.CumulativeProbability(double.NaN));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenASettingIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double setting)
    {
        Assert.Throws<ArgumentOutOfRangeException>("mean", () => new InverseGaussian(setting, 1));
        Assert.Throws<ArgumentOutOfRangeException>("shape", () => new InverseGaussian(1, setting));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "probability", () => new InverseGaussian(2, 3).Quantile(probability));
    }
}
