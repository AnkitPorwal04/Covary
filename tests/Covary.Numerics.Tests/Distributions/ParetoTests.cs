using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class ParetoTests
{
    [Fact]
    public void Members_WhenShapeIsThree_MatchHandWorkedValues()
    {
        // above 4 lies (2 / 4)^3 = 1/8, and the density there is 3 / 4 * 1/8
        var pareto = new Pareto(shape: 3, min: 2);

        Assert.Equal(1 / 8.0, pareto.ProbabilityAbove(4), 1e-15);
        Assert.Equal(7 / 8.0, pareto.CumulativeProbability(4), 1e-15);
        Assert.Equal(3 / 32.0, pareto.Density(4), 1e-15);
        Assert.Equal(Math.Log(3 / 32.0), pareto.LogDensity(4), 1e-14);
        Assert.Equal(4, pareto.Quantile(7 / 8.0), 1e-14);

        // the average of x is the area under 3 * 2^3 / x^3 from 2 on, which is 3, and that of x^2 is 12
        Assert.Equal(3, pareto.Mean, 1e-15);
        Assert.Equal(12 - 9, pareto.Variance, 1e-14);
        Assert.Equal(Math.Sqrt(3), pareto.StandardDeviation, 1e-14);
    }

    [Fact]
    public void Fit_WhenGivenWorkedExample_IsOneOverTheMeanLog()
    {
        // the logs of 2 / 2, 4 / 2 and 8 / 2 are 0, log(2) and 2 * log(2), with a mean of log(2)
        var fitted = Pareto.Fit([2, 4, 8], min: 2);

        Assert.Equal(1 / Math.Log(2), fitted.Shape, 1e-15);
        Assert.Equal(2, fitted.Min);
    }

    [Fact]
    public void Fit_WhenValuesAreCloseToMin_KeepsItsDigits()
    {
        // for a small x, 1 / log(1 + x) is 1 / x + 1/2, and here x = 2^-30 / 3
        var fitted = Pareto.Fit([3 + Math.Pow(2, -30)], min: 3);

        var expected = 3 * Math.Pow(2, 30) + 0.5;
        Assert.Equal(expected, fitted.Shape, 1e-14 * expected);
    }

    [Fact]
    public void Fit_WhenThereIsNoShape_SpeaksOfTheValues()
    {
        var below = Assert.Throws<ArgumentException>("values", () => Pareto.Fit([3, 1], min: 2));
        Assert.StartsWith("values[1] is 1, but must be at least 2", below.Message);
        Assert.Throws<ArgumentOutOfRangeException>("min", () => Pareto.Fit([3, 1], min: 0));

        var equal = Assert.Throws<CalculationException>(() => Pareto.Fit([2, 2], min: 2));
        Assert.StartsWith("values are all 2", equal.Message);

        // 0.1 + 0.2 is 0.3 and a little more, which is only rounding
        Assert.Throws<CalculationException>(() => Pareto.Fit([0.1 + 0.2, 0.3], min: 0.3));
    }

    [Fact]
    public void ProbabilityAbove_WhenAFifthOwnsMostOfIt_IsAFifth()
    {
        // the share of the total above x is (min / x)^(shape - 1), so the richest fifth, with (min / x)^shape = 1/5,
        // have (1/5)^(1 - 1 / shape) = 0.8 of it for shape = log(5) / log(4) = 1.16
        var wealth = new Pareto(shape: Math.Log(5) / Math.Log(4), min: 1000);
        var x = wealth.Quantile(0.8);

        Assert.Equal(0.2, wealth.ProbabilityAbove(x), 1e-14);
        Assert.Equal(0.8, Math.Pow(1000 / x, wealth.Shape - 1), 1e-14);
    }

    [Fact]
    public void Members_WhenComparedWithHighPrecisionValues_Agree()
    {
        // from mpmath, to 40 digits
        var pareto = new Pareto(shape: 2.5, min: 3);

        Assert.Equal(0.512860710371253261, pareto.CumulativeProbability(4), 1e-15);
        Assert.Equal(0.304462056017966712, pareto.Density(4), 1e-15);
        Assert.Equal(1.55884572681198956e-24, pareto.ProbabilityAbove(1e10), 1e-36);
        Assert.Equal(9.9433620520199604, pareto.Quantile(0.95), 1e-13);

        // 2^-40 above the minimum, where 1 - (min / x)^shape would keep 4 digits
        Assert.Equal(7.57912251477037098e-13, pareto.CumulativeProbability(3 + Math.Pow(2, -40)), 1e-27);
    }

    [Theory]
    [InlineData(1, double.PositiveInfinity, double.NaN)]
    [InlineData(1.5, 3, double.PositiveInfinity)] // 1.5 / 0.5
    [InlineData(2, 2, double.PositiveInfinity)]
    [InlineData(4, 4 / 3.0, 2 / 9.0)] // (4/3)^2 / (4 * 2)
    public void MeanAndVariance_WhenTheTailIsHeavy_SayWhatIsInfinite(double shape, double mean, double variance)
    {
        var pareto = new Pareto(shape, min: 1);

        Assert.Equal(mean, pareto.Mean);
        Assert.Equal(variance, pareto.Variance, 1e-15);
    }

    [Fact]
    public void DensityAndProbabilities_WhenOutsideTheRange_StopAtTheEnds()
    {
        var pareto = new Pareto(shape: 3, min: 2);

        Assert.Equal(1.5, pareto.Density(2), 1e-15);
        Assert.Equal(0, pareto.Density(1.9));
        Assert.Equal(double.NegativeInfinity, pareto.LogDensity(-1));
        Assert.Equal(0, pareto.CumulativeProbability(-1));
        Assert.Equal(1, pareto.ProbabilityAbove(-1));
        Assert.Equal(2, pareto.Quantile(0));
        Assert.Equal(0, pareto.Density(double.PositiveInfinity));
        Assert.Equal(double.NaN, pareto.Density(double.NaN));
        Assert.Equal(double.NaN, pareto.CumulativeProbability(double.NaN));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability()
    {
        const int Count = 100_000;
        var pareto = new Pareto(shape: 5, min: 2);

        var draws = pareto.Sample(new Random(1), Count);

        AssertMean(pareto.Mean, draws.Mean(), pareto.Variance, Count);
        foreach (var share in new[] { 0.05, 0.25, 0.5, 0.75, 0.95 })
        {
            var x = pareto.Quantile(share);
            AssertShare(share, draws.Count(draw => draw <= x), Count);
        }
    }

    [Fact]
    public void Sample_WhenRandomIsAtAnEnd_IsFinite()
    {
        Assert.True(double.IsFinite(new Pareto(shape: 5, min: 2).Sample(new FixedRandom(0))));
        Assert.True(double.IsFinite(new Pareto(shape: 5, min: 2).Sample(new FixedRandom(FixedRandom.Largest))));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenASettingIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double setting)
    {
        Assert.Throws<ArgumentOutOfRangeException>("shape", () => new Pareto(setting, 1));
        Assert.Throws<ArgumentOutOfRangeException>("min", () => new Pareto(1, setting));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsOutOfRange_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Pareto(3, 2).Quantile(probability));
    }
}
