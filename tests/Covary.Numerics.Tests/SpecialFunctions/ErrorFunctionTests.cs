using Covary.Numerics.Calculus;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class ErrorFunctionTests
{
    [Fact]
    public void Erf_WhenXIsSmall_MatchesTheFirstTermsByHand()
    {
        // exp(-t^2) = 1 - t^2 + t^4 / 2 - ..., and the area under each power from 0 to 0.1 is easy
        // 0.1 - 0.1^3 / 3 + 0.1^5 / 10 = 0.0996676667. The next term, 0.1^7 / 42, is 2e-9
        Assert.Equal(2 / Math.Sqrt(Math.PI) * 0.0996676667, ErrorFunction.Erf(0.1), 5e-9);
    }

    [Theory]
    [InlineData(1, 0.682689492137085898)]
    [InlineData(2, 0.954499736103641585)]
    [InlineData(3, 0.997300203936739811)]
    public void Erf_WhenGivenDeviationsOverRootTwo_Is68Then95Then99Percent(int deviations, double expected)
    {
        // expected values are to 40 digits, from Python's mpmath
        Assert.Equal(expected, ErrorFunction.Erf(deviations / Math.Sqrt(2)), 1e-15);
    }

    [Theory]
    [InlineData(1e-20, 1.12837916709551251e-20)]
    [InlineData(0.5, 0.520499877813046538)]
    [InlineData(1, 0.842700792949714869)]
    [InlineData(1.2499999, 0.922900104604343015)] // the method changes at 1.25
    [InlineData(1.25, 0.92290012825645823)]
    [InlineData(1.0001680678921603, 0.84277054746701797)]
    [InlineData(2, 0.995322265018952734)]
    [InlineData(3.5, 0.999999256901627659)]
    public void Erf_WhenComparedWithHighPrecisionValues_KeepsItsDigits(double x, double expected)
    {
        // from mpmath, as above
        Assert.Equal(expected, ErrorFunction.Erf(x), 1e-15 * expected);
        Assert.Equal(-expected, ErrorFunction.Erf(-x), 1e-15 * expected);
    }

    [Theory]
    [InlineData(-3, 1.99997790950300141)]
    [InlineData(1, 0.157299207050285131)]
    [InlineData(1.2499999, 0.0770998953956569849)]
    [InlineData(1.25, 0.0770998717435417699)]
    [InlineData(2, 4.67773498104726584e-3)]
    [InlineData(5, 1.53745979442803485e-12)]
    [InlineData(10, 2.08848758376254476e-45)]
    [InlineData(20, 5.39586561160790093e-176)]
    [InlineData(24.21556463912854, 5.00574729730557666e-257)]
    [InlineData(25.7, 3.11889993300738355e-289)]
    [InlineData(26, 5.66319240885614285e-296)]
    public void Erfc_WhenComparedWithHighPrecisionValues_KeepsItsDigits(double x, double expected)
    {
        // from mpmath, as above. At x = 25.7, rounding x^2 = 660.49 moves it by up to 6e-14, and exp would turn that
        // into the same share of the answer
        Assert.Equal(expected, ErrorFunction.Erfc(x), 5e-15 * expected);
    }

    [Fact]
    public void Erfc_WhenComparedWithTheGammaFunction_Agrees()
    {
        // put u = t^2 in the area for gamma(1/2). It becomes the area under 2 * exp(-t^2), so the shares are the same
        var random = new Random(1);
        for (var i = 0; i < 1000; i++)
        {
            var x = 26 * random.NextDouble();
            var expected = GammaFunction.RegularizedUpper(0.5, x * x);

            Assert.Equal(expected, ErrorFunction.Erfc(x), 1e-12 * expected);
            Assert.Equal(1 - expected, ErrorFunction.Erf(x), 1e-14);
        }
    }

    [Fact]
    public void ErfAndErfc_WhenXIsZeroInfiniteOrNaN_ReturnTheLimitOrNaN()
    {
        Assert.Equal(0, ErrorFunction.Erf(0));
        Assert.Equal(1, ErrorFunction.Erf(double.PositiveInfinity));
        Assert.Equal(-1, ErrorFunction.Erf(double.NegativeInfinity));
        Assert.Equal(double.NaN, ErrorFunction.Erf(double.NaN));

        Assert.Equal(1, ErrorFunction.Erfc(0));
        Assert.Equal(0, ErrorFunction.Erfc(double.PositiveInfinity));
        Assert.Equal(2, ErrorFunction.Erfc(double.NegativeInfinity));
        Assert.Equal(double.NaN, ErrorFunction.Erfc(double.NaN));
    }

    [Theory]
    [InlineData(1e154)]
    [InlineData(1e155)] // 2 * x^2 is infinite from about 9.5e153 on
    [InlineData(double.MaxValue)]
    public void ErfAndErfc_WhenXIsHuge_ReachTheirLimits(double x)
    {
        Assert.Equal(1, ErrorFunction.Erf(x));
        Assert.Equal(-1, ErrorFunction.Erf(-x));
        Assert.Equal(0, ErrorFunction.Erfc(x));
        Assert.Equal(2, ErrorFunction.Erfc(-x));
    }

    [Theory]
    [InlineData(1e-300, 1.00000000000000003e-300)]
    [InlineData(0.1, 0.0993359923978528666)]
    [InlineData(1, 0.538079506912768419)]
    [InlineData(3, 0.178271030610558287)]
    [InlineData(6.4999999, 0.0778678202142345764)] // the method changes at 6.5
    [InlineData(6.5, 0.0778678189860698714)]
    [InlineData(10, 0.050253847187598528)]
    [InlineData(1e6, 5.0000000000025e-7)]
    public void Dawson_WhenComparedWithHighPrecisionValues_KeepsItsDigits(double x, double expected)
    {
        // expected values are to 50 digits, from Python's mpmath
        Assert.Equal(1, ErrorFunction.Dawson(x) / expected, 5e-15);
        Assert.Equal(-ErrorFunction.Dawson(x), ErrorFunction.Dawson(-x));
    }

    [Fact]
    public void Dawson_WhenDifferentiated_MeetsItsEquation()
    {
        // by the product rule, F(x) = exp(-x^2) * area(x) has the slope 1 - 2 * x * F(x). At the top that is 0
        foreach (var x in new[] { -2, 0.1, 0.9241388730, 3, 6.4, 9 })
        {
            var slope = 1 - 2 * x * ErrorFunction.Dawson(x);

            Assert.Equal(slope, Derivative.At(ErrorFunction.Dawson, x, 0.5), 1e-10);
        }
    }

    [Fact]
    public void Dawson_WhenXIsZeroInfiniteOrNaN_ReturnsTheLimitOrNaN()
    {
        Assert.Equal(0, ErrorFunction.Dawson(0));
        Assert.Equal(0, ErrorFunction.Dawson(double.PositiveInfinity));
        Assert.Equal(0, ErrorFunction.Dawson(double.NegativeInfinity));
        Assert.Equal(double.NaN, ErrorFunction.Dawson(double.NaN));
    }
}
