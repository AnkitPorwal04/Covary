using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class TriangularTests
{
    [Fact]
    public void Members_WhenGivenThreeGuesses_MatchHandWorkedValues()
    {
        var days = new Triangular(min: 2, mode: 3, max: 8);

        // the height is 2 / 6. At 4 the right side has 4 of its 5 days left, so the density is 4/5 of that
        // above 4 is a triangle with an area of 4 * 4/15 / 2 = 8/15, and below 2.5 one of 0.5 * 1/6 / 2 = 1/24
        Assert.Equal(1 / 3.0, days.Density(3), 1e-15);
        Assert.Equal(4 / 15.0, days.Density(4), 1e-15);
        Assert.Equal(Math.Log(4 / 15.0), days.LogDensity(4), 1e-15);
        Assert.Equal(8 / 15.0, days.ProbabilityAbove(4), 1e-15);
        Assert.Equal(7 / 15.0, days.CumulativeProbability(4), 1e-15);
        Assert.Equal(1 / 24.0, days.CumulativeProbability(2.5), 1e-15);
        Assert.Equal(4, days.Quantile(7 / 15.0), 1e-14);
        Assert.Equal(2.5, days.Quantile(1 / 24.0), 1e-14);

        // the sides are 1 and 5 wide
        Assert.Equal(13 / 3.0, days.Mean, 1e-15);
        Assert.Equal((1 + 5 + 25) / 18.0, days.Variance, 1e-15);
        Assert.Equal(Math.Sqrt(31 / 18.0), days.StandardDeviation, 1e-15);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void Members_WhenTheModeIsAnEnd_AreThoseOfARightAngledTriangle(double mode)
    {
        // the larger of two uniform values between 0 and 1 is below x with a probability of x^2, and has a mode of 1
        // the smaller one is its mirror image
        var triangular = new Triangular(0, mode, 1);
        var x = mode == 1 ? 0.3 : 0.7;

        Assert.Equal(2, triangular.Density(mode));
        Assert.Equal(0, triangular.Density(1 - mode));
        Assert.Equal(mode == 1 ? 0.09 : 0.91, triangular.CumulativeProbability(x), 1e-15);
        Assert.Equal(mode == 1 ? 0.91 : 0.09, triangular.ProbabilityAbove(x), 1e-15);
        Assert.Equal(0, triangular.Quantile(0));
        Assert.Equal(1, triangular.Quantile(1));
    }

    [Fact]
    public void Probabilities_WhenXIsCloseToAModeAtAnEnd_KeepTheirDigits()
    {
        // from 0 to x the area is 1 - (1 - x)^2 = 2x - x^2. Worked out as 1 - (1 - x)^2, only 7 digits would be right
        Assert.Equal(9.99999999975e-11, new Triangular(0, 0, 1).CumulativeProbability(5e-11), 1e-24);
        Assert.Equal(9.99999999975e-11, new Triangular(-1, 0, 0).ProbabilityAbove(-5e-11), 1e-24);
    }

    [Fact]
    public void ProbabilityAbove_WhenXIsJustBelowMax_KeepsItsDigits()
    {
        // d below max is a triangle with an area of d^2 / (width * right side) = d^2 / 2
        var d = Math.Pow(2, -60);

        Assert.Equal(d * d / 2, new Triangular(-2, -1, 0).ProbabilityAbove(-d));
    }

    [Fact]
    public void DensityAndProbabilities_WhenOutsideTheRangeOrNaN_ReturnTheLimitOrNaN()
    {
        var triangular = new Triangular(2, 3, 8);

        Assert.Equal(0, triangular.Density(1.9));
        Assert.Equal(double.NegativeInfinity, triangular.LogDensity(8.1));
        Assert.Equal(double.NaN, triangular.Density(double.NaN));
        Assert.Equal(double.NaN, triangular.CumulativeProbability(double.NaN));
        Assert.Equal(double.NaN, triangular.ProbabilityAbove(double.NaN));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability()
    {
        const int Count = 100_000;
        var triangular = new Triangular(2, 3, 8);

        var draws = triangular.Sample(new Random(1), Count);

        AssertMean(triangular.Mean, draws.Mean(), triangular.Variance, Count);
        foreach (var x in new[] { 2.5, 3, 4, 6 })
        {
            AssertShare(triangular.CumulativeProbability(x), draws.Count(draw => draw <= x), Count);
        }
    }

    [Theory]
    [InlineData(double.NaN, 3, 8, "min")]
    [InlineData(2, 2, 2, "max")]
    [InlineData(2, 3, double.PositiveInfinity, "max")]
    [InlineData(-1e308, 3, 1e308, "max")] // the width, 2e308, is past the largest double
    [InlineData(2, 1.9, 8, "mode")]
    [InlineData(2, 8, 3, "mode")] // the order of Math.NET
    [InlineData(2, double.NaN, 8, "mode")]
    public void Constructor_WhenTheNumbersAreNotInOrder_NamesTheWrongOne(
        double min, double mode, double max, string wrong)
    {
        Assert.Throws<ArgumentOutOfRangeException>(wrong, () => new Triangular(min, mode, max));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotBetweenZeroAndOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Triangular(2, 3, 8).Quantile(probability));
    }
}
