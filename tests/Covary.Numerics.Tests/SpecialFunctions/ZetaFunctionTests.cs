using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class ZetaFunctionTests
{
    [Fact]
    public void Riemann_WhenSIsWhole_MatchesTheValuesOfEuler()
    {
        Assert.Equal(1, ZetaFunction.Riemann(2) / (Math.PI * Math.PI / 6), 1e-15);
        Assert.Equal(1, ZetaFunction.Riemann(4) / (Math.Pow(Math.PI, 4) / 90), 1e-15);
        Assert.Equal(-0.5, ZetaFunction.Riemann(0), 1e-14);
        Assert.Equal(-1 / 12.0, ZetaFunction.Riemann(-1), 1e-15);
        Assert.Equal(1 / 120.0, ZetaFunction.Riemann(-3), 1e-16);
        Assert.Equal(0, ZetaFunction.Riemann(-2));
        Assert.Equal(0, ZetaFunction.Riemann(-300));
    }

    [Theory]
    [InlineData(-255.59194126538952, 1.66602227689108318e+301)] // 1 - s is rounded here
    [InlineData(-250.5, 1.3106450149434268e+293)]
    [InlineData(-20.3, -54.6333645279703754)]
    [InlineData(-1.5, -0.0254852018898330359)]
    [InlineData(-0.1, -0.417228040767366853)] // the method changes just below this
    [InlineData(-0.10000001, -0.417228033319634851)]
    [InlineData(0.5, -1.46035450880958681)]
    [InlineData(0.999, -999.422857155787902)]
    [InlineData(1.001, 1000.57728847601163)]
    [InlineData(1.5, 2.61237534868548834)]
    [InlineData(3, 1.20205690315959429)]
    [InlineData(20, 1.00000095396203387)]
    [InlineData(1e300, 1)]
    public void Riemann_WhenComparedWithHighPrecisionValues_KeepsItsDigits(double s, double expected)
    {
        // expected values are to 50 digits, from Python's mpmath
        Assert.Equal(1, ZetaFunction.Riemann(s) / expected, 6e-14);
    }

    [Fact]
    public void Riemann_WhenSIsAboveOne_IsTheProductOverThePrimes()
    {
        // Euler: every whole number is one product of primes, so the sum is the product of 1 / (1 - 1 / p^s)
        int[] primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];
        var product = primes.Aggregate(1.0, (total, p) => total / (1 - Math.Pow(p, -10)));

        // the next prime, 53, changes it by 1 / 53^10 = 6e-18
        Assert.Equal(product, ZetaFunction.Riemann(10), 1e-15);
    }

    [Fact]
    public void Riemann_WhenThereIsNoAnswer_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("s", () => ZetaFunction.Riemann(1));
        Assert.Throws<ArgumentOutOfRangeException>("s", () => ZetaFunction.Riemann(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("s", () => ZetaFunction.Riemann(double.PositiveInfinity));
    }
}
