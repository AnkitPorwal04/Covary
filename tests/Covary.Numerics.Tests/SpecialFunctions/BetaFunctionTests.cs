using Covary.Numerics.Distributions;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class BetaFunctionTests
{
    [Theory]
    [InlineData(0.01)]
    [InlineData(0.3)]
    [InlineData(0.5)]
    [InlineData(0.99)]
    public void Regularized_WhenThereIsAFormula_MatchesIt(double x)
    {
        // a * t^(a - 1) has the area x^a, and b * (1 - t)^(b - 1) has the area 1 - (1 - x)^b
        Assert.Equal(Math.Pow(x, 4.5), BetaFunction.Regularized(4.5, 1, x), 1e-15);
        Assert.Equal(1 - Math.Pow(1 - x, 4.5), BetaFunction.Regularized(1, 4.5, x), 1e-14);

        // 6 * t * (1 - t) has the area 3x^2 - 2x^3
        Assert.Equal(x * x * (3 - 2 * x), BetaFunction.Regularized(2, 2, x), 1e-14);

        // asin(root(t)) has the slope 1 / (2 * root(t * (1 - t))), and runs from 0 to pi / 2
        Assert.Equal(Math.Asin(Math.Sqrt(x)) * 2 / Math.PI, BetaFunction.Regularized(0.5, 0.5, x), 1e-14);
    }

    [Fact]
    public void Regularized_WhenSettingsAreWhole_IsTheChanceOfEnoughSuccesses()
    {
        // draw 10 uniform numbers. The 4th smallest has a Beta(4, 7), and it is below 0.3 when at least 4 of them are
        // each is below 0.3 with a probability of 0.3, so the number of them that are is a Binomial
        var atLeastFour = new Binomial(10, 0.3).ProbabilityAbove(3);

        Assert.Equal(atLeastFour, BetaFunction.Regularized(4, 7, 0.3), 1e-14);
    }

    [Theory]
    [InlineData(0.5, 2.5, 0.1, 0.510410255435572509)]
    [InlineData(8, 4, 0.436, 0.0502648709620998201)]
    [InlineData(2.5, 300, 1e-10, 4.71992661743210855e-20)]
    [InlineData(30, 70, 0.02, 5.7369521886880506e-27)]
    [InlineData(1000, 2000, 0.35, 1 - 0.0270954956831150789)]
    [InlineData(1_000_000, 1_000_000, 0.4975, 7.68489970515724302e-13)]
    public void Regularized_WhenComparedWithHighPrecisionValues_KeepsItsDigits(
        double a, double b, double x, double expected)
    {
        // expected values are a series for the area that only adds, taken to 38 digits in Python's mpmath
        // rounding 1 - x costs the most at a million, where one last digit of x moves the answer by about 1e-12 of it
        Assert.Equal(expected, BetaFunction.Regularized(a, b, x), 1e-12 * expected);
    }

    [Fact]
    public void Regularized_WhenASettingIsNearZero_KeepsFourteenDecimalPlaces()
    {
        // expected values are from mpmath, as above. For b near 0, nearly all of the area is next to 1
        Assert.Equal(2.41987024223e-10, BetaFunction.Regularized(0.5, 1e-10, 0.7), 1e-14);
        Assert.Equal(2.41987024267e-17, BetaFunction.Regularized(0.5, 1e-17, 0.7), 1e-14);
    }

    [Theory]
    [InlineData(1e-100, 2, 1)]
    [InlineData(1e-310, 2, 1)]
    [InlineData(2, 1e-310, 0)]
    [InlineData(1e-300, 1e-300, 0.5)]
    [InlineData(1e-20, 3e-20, 0.75)]
    public void Regularized_WhenParametersAreTiny_HasAllOfTheAreaAtTheEnds(double a, double b, double shareAtZero)
    {
        // t^(a - 1) has the area x^a / a, which is 1 / a for a tiny a and any x that a double can hold. So the areas at
        // the two ends are 1 / a and 1 / b, and the share of the first is b / (a + b)
        Assert.Equal(shareAtZero, BetaFunction.Regularized(a, b, 1e-300), 2e-14);
        Assert.Equal(shareAtZero, BetaFunction.Regularized(a, b, 0.7), 2e-14);
        Assert.Equal(1, BetaFunction.Regularized(a, b, 1));
    }

    [Theory]
    [InlineData(1e-10)]
    [InlineData(10)]
    [InlineData(900_000)]
    public void Regularized_WhenOnlyOneParameterIsHuge_IsZeroOrOneFarFromTheMean(double small)
    {
        // the share is close to 0 or to 1, by far less than the distance to x. The fraction overflowed, which gave NaN
        foreach (var x in new[] { 1e-20, 0.3, 0.9 })
        {
            Assert.Equal(1, BetaFunction.Regularized(small, 1e160, x));
            Assert.Equal(0, BetaFunction.Regularized(1e160, small, x));
        }
    }

    [Fact]
    public void Regularized_WhenRoundingWouldPassOne_IsOne()
    {
        // for a near 0, nearly all of the area is next to 0
        Assert.Equal(1, BetaFunction.Regularized(8.933236135509408e-18, 2.5, 0.2219296818205671));
    }

    [Fact]
    public void Regularized_WhenXIsAtAnEnd_IsZeroOrOne()
    {
        Assert.Equal(0, BetaFunction.Regularized(0.5, 3, 0));
        Assert.Equal(1, BetaFunction.Regularized(0.5, 3, 1));
        Assert.Equal(double.NaN, BetaFunction.Regularized(0.5, 3, double.NaN));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Regularized_WhenASettingIsNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(double setting)
    {
        Assert.Throws<ArgumentOutOfRangeException>("a", () => BetaFunction.Regularized(setting, 1, 0.5));
        Assert.Throws<ArgumentOutOfRangeException>("b", () => BetaFunction.Regularized(1, setting, 0.5));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    public void Regularized_WhenXIsOutsideZeroToOne_ThrowsArgumentOutOfRangeException(double x)
    {
        Assert.Throws<ArgumentOutOfRangeException>("x", () => BetaFunction.Regularized(1, 1, x));
    }
}
