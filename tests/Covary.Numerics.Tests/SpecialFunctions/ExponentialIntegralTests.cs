using Covary.Numerics.Arithmetic;
using Covary.Numerics.Calculus;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class ExponentialIntegralTests
{
    [Fact]
    public void E1AndEi_WhenXIsSmall_MatchTheFirstTermsByHand()
    {
        // Ei(x) = 0.5772157 + log(x) + x + x^2 / 4 + x^3 / 18 + ..., and log(0.1) = -2.3025851
        // at 0.1 that is -1.7253694 + 0.1 + 0.0025 + 0.0000556. The next term, x^4 / 96, is 1e-6
        Assert.Equal(-1.6228138, ExponentialIntegral.Ei(0.1), 2e-6);

        // E1(x) is -Ei(-x), so the odd terms change sign: 1.7253694 + 0.1 - 0.0025 + 0.0000556
        Assert.Equal(1.8229250, ExponentialIntegral.E1(0.1), 2e-6);
    }

    [Theory]
    [InlineData(1e-300, 690.198312233312172)]
    [InlineData(0.5, 0.559773594776160812)]
    [InlineData(0.9999999, 0.21938397118346805)] // the method changes at 1
    [InlineData(1, 0.219383934395520274)]
    [InlineData(2, 0.0489005107080611196)]
    [InlineData(10, 4.15696892968532428e-6)]
    [InlineData(700, 1.40651876623403292e-307)]
    public void E1_WhenComparedWithHighPrecisionValues_KeepsItsDigits(double x, double expected)
    {
        // expected values are to 60 digits, from Python's mpmath
        Assert.Equal(1, ExponentialIntegral.E1(x) / expected, 3e-15);
        Assert.Equal(1, ExponentialIntegral.Ei(-x) / -expected, 3e-15);
    }

    [Theory]
    [InlineData(1e-300, -690.198312233312172)]
    [InlineData(1, 1.89511781635593676)]
    [InlineData(10, 2492.22897624187776)]
    [InlineData(30, 3.68973209407274197e11)]
    [InlineData(39.999999, 6.03971237898245427e15)] // the method changes at 40
    [InlineData(40, 6.03971826361124158e15)]
    [InlineData(100, 2.71555274485387982e41)]
    [InlineData(715, 4.6436256703705711e307)] // exp(715) is too large for a double
    public void Ei_WhenComparedWithHighPrecisionValues_KeepsItsDigits(double x, double expected)
    {
        // from mpmath, as above
        Assert.Equal(1, ExponentialIntegral.Ei(x) / expected, 5e-15);
    }

    [Theory]
    [InlineData(1e-300, -1.44555862891965093e-303, 1e-13)]
    [InlineData(0.5, -0.378671043061087977, 5e-15)]
    [InlineData(0.999999, -13.2382953930340273, 5e-15)]
    [InlineData(1.000001, -13.2382943931450496, 5e-15)]
    [InlineData(2, 1.04516378011749278, 5e-15)]
    [InlineData(1e6, 78627.5491594621819, 5e-15)]
    [InlineData(1e24, 1.84355997673663475e22, 1e-14)]
    [InlineData(1e300, 1.44975005266933637e297, 1e-13)]
    public void LogarithmicIntegral_WhenComparedWithHighPrecisionValues_KeepsItsDigits(
        double x, double expected, double tolerance)
    {
        // from mpmath, as above. Rounding log(1e300) = 690.8 moves it by up to 6e-14, and exp turns that into the same
        // share of the answer
        Assert.Equal(1, ExponentialIntegral.LogarithmicIntegral(x) / expected, tolerance);
    }

    [Fact]
    public void EiAndLogarithmicIntegral_WhenXIsNextToTheirZero_AreRightTo15DecimalPlaces()
    {
        // from mpmath, at the doubles nearest to the zeros
        Assert.Equal(-5.11969893656e-17, ExponentialIntegral.Ei(0.3725074107813666), 1e-15);
        Assert.Equal(1.2958497703e-16, ExponentialIntegral.LogarithmicIntegral(1.451369234883381), 1e-15);
    }

    [Fact]
    public void E1_WhenXIsRandom_LiesBetweenItsBounds()
    {
        // exp(-x) * log(1 + 2 / x) / 2 < E1(x) < exp(-x) * log(1 + 1 / x), which is 5.1.20 of Abramowitz and Stegun
        var random = new Random(1);
        for (var i = 0; i < 1000; i++)
        {
            var x = Math.Pow(10, 6 * random.NextDouble() - 4);
            var lower = Math.Exp(-x) * Math.Log(1 + 2 / x) / 2;
            var upper = Math.Exp(-x) * Math.Log(1 + 1 / x);

            Assert.InRange(ExponentialIntegral.E1(x), lower, upper);
        }
    }

    [Fact]
    public void All_WhenDifferentiated_GiveTheCurveAboveTheArea()
    {
        var random = new Random(1);
        for (var i = 0; i < 100; i++)
        {
            var x = 1.5 + 50 * random.NextDouble();

            Assert.Equal(1, Derivative.At(ExponentialIntegral.E1, x, 0.5) / (-Math.Exp(-x) / x), 1e-9);
            Assert.Equal(1, Derivative.At(ExponentialIntegral.Ei, x, 0.5) / (Math.Exp(x) / x), 1e-9);
            Assert.Equal(1, Derivative.At(ExponentialIntegral.LogarithmicIntegral, x, 0.3) * Math.Log(x), 1e-9);
        }
    }

    [Fact]
    public void LogarithmicIntegral_WhenXIsAMillion_IsCloseToTheNumberOfPrimes()
    {
        // there are 78,498 primes up to a million. li gives 78,628, and the simpler x / log(x) only 72,382
        var primes = WholeNumbers.PrimesUpTo(1_000_000).Length;

        Assert.Equal(primes, ExponentialIntegral.LogarithmicIntegral(1_000_000), 0.002 * primes);
    }

    [Fact]
    public void All_WhenXIsInfiniteOrTheAnswerIsOutOfRange_ReturnTheLimit()
    {
        Assert.Equal(0, ExponentialIntegral.E1(double.PositiveInfinity));
        Assert.Equal(0, ExponentialIntegral.E1(1e300));
        Assert.Equal(0, ExponentialIntegral.Ei(double.NegativeInfinity));
        Assert.Equal(double.PositiveInfinity, ExponentialIntegral.Ei(double.PositiveInfinity));
        Assert.Equal(double.PositiveInfinity, ExponentialIntegral.Ei(1e300));
        Assert.Equal(0, ExponentialIntegral.LogarithmicIntegral(0));
        Assert.Equal(double.PositiveInfinity, ExponentialIntegral.LogarithmicIntegral(double.PositiveInfinity));
    }

    [Fact]
    public void All_WhenThereIsNoAnswer_ThrowArgumentOutOfRangeException()
    {
        var error = Assert.Throws<ArgumentOutOfRangeException>("x", () => ExponentialIntegral.E1(-1));
        Assert.Contains("use Ei", error.Message);
        Assert.Throws<ArgumentOutOfRangeException>("x", () => ExponentialIntegral.E1(0));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => ExponentialIntegral.E1(double.NaN));

        Assert.Throws<ArgumentOutOfRangeException>("x", () => ExponentialIntegral.Ei(0));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => ExponentialIntegral.Ei(double.NaN));

        Assert.Throws<ArgumentOutOfRangeException>("x", () => ExponentialIntegral.LogarithmicIntegral(-1));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => ExponentialIntegral.LogarithmicIntegral(1));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => ExponentialIntegral.LogarithmicIntegral(double.NaN));
    }
}
