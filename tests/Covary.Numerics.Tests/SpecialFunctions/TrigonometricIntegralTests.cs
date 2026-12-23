using Covary.Numerics.Calculus;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class TrigonometricIntegralTests
{
    [Fact]
    public void SiAndCi_WhenXIsSmall_MatchTheFirstTermsByHand()
    {
        // sin(t) / t = 1 - t^2 / 6 + ..., and the area from 0 to 0.1 is 0.1 - 0.1^3 / 18. The next term is 2e-8
        Assert.Equal(0.0999444, TrigonometricIntegral.Si(0.1), 1e-7);

        // Ci(x) = 0.5772157 + log(x) - x^2 / 4 + ..., and log(0.1) = -2.3025851. The next term, x^4 / 96, is 1e-6
        Assert.Equal(-1.7278694, TrigonometricIntegral.Ci(0.1), 2e-6);
    }

    [Theory]
    [InlineData(1e-300, 1e-300, -690.198312233312172)]
    [InlineData(0.5, 0.493107418043066689, -0.177784078806612901)]
    [InlineData(1, 0.946083070367183015, 0.337403922900968135)]
    [InlineData(1.5, 1.32468353117211968, 0.470356317195399887)]
    [InlineData(2.9999999, 1.84865252329546627, 0.119629819007750475)] // the method changes at 3
    [InlineData(3, 1.84865252799946826, 0.119629786008000328)]
    [InlineData(9, 1.6650400758296025, 0.0553475313331336071)]
    [InlineData(20, 1.54824170104343984, 0.0444198208453533165)]
    [InlineData(1e6, 1.57079539004311908, -3.49994438922720493e-7)]
    [InlineData(1e300, 1.57079632679489662, -8.17881912115908554e-301)]
    public void SiAndCi_WhenComparedWithHighPrecisionValues_KeepTheirDigits(double x, double si, double ci)
    {
        // expected values are to 60 digits, from Python's mpmath
        Assert.Equal(1, TrigonometricIntegral.Si(x) / si, 1e-15);
        Assert.Equal(-si, TrigonometricIntegral.Si(-x), 1e-15 * si);
        Assert.Equal(1, TrigonometricIntegral.Ci(x) / ci, 1e-14);
    }

    [Theory]
    [InlineData(0.6165054856207162, -9.12151279894e-17)]
    [InlineData(3.3841804225511862, 5.65685220157e-17)]
    public void Ci_WhenXIsNextToAZero_IsRightToTheHeightOfTheWave(double x, double expected)
    {
        // from mpmath, at the doubles nearest to the first two zeros
        Assert.Equal(expected, TrigonometricIntegral.Ci(x), 1e-15);
    }

    [Fact]
    public void SiAndCi_WhenDifferentiated_GiveTheCurveAboveTheArea()
    {
        var random = new Random(1);
        for (var i = 0; i < 100; i++)
        {
            var x = 1.5 + 50 * random.NextDouble();

            Assert.Equal(Math.Sin(x) / x, Derivative.At(TrigonometricIntegral.Si, x, 0.5), 1e-10);
            Assert.Equal(Math.Cos(x) / x, Derivative.At(TrigonometricIntegral.Ci, x, 0.5), 1e-10);
        }
    }

    [Fact]
    public void Si_WhenXIsPi_IsTheOvershootOfAFourierSeries()
    {
        // a wave that jumps from -1 to 1 at 0 is 4 / pi * (sin(t) + sin(3t) / 3 + sin(5t) / 5 + ...)
        // the first n terms are highest at t = pi / (2 * n), and there they add up to about 2 / pi * Si(pi) = 1.179
        const int Terms = 1000;
        var highest = 0.0;
        for (var k = 1; k < 2 * Terms; k += 2)
        {
            highest += 4 / Math.PI * Math.Sin(k * Math.PI / (2 * Terms)) / k;
        }

        Assert.Equal(highest, 2 / Math.PI * TrigonometricIntegral.Si(Math.PI), 1e-6);
    }

    [Fact]
    public void SiAndCi_WhenXIsZeroOrInfinite_ReturnTheLimit()
    {
        Assert.Equal(0, TrigonometricIntegral.Si(0));
        Assert.Equal(Math.PI / 2, TrigonometricIntegral.Si(double.PositiveInfinity));
        Assert.Equal(-Math.PI / 2, TrigonometricIntegral.Si(double.NegativeInfinity));
        Assert.Equal(0, TrigonometricIntegral.Ci(double.PositiveInfinity));
    }

    [Fact]
    public void SiAndCi_WhenThereIsNoAnswer_ThrowArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("x", () => TrigonometricIntegral.Si(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => TrigonometricIntegral.Ci(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => TrigonometricIntegral.Ci(0));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => TrigonometricIntegral.Ci(-1));
    }

    [Theory]
    [InlineData(1e-100, 5.23598775598298904e-301, 1.00000000000000002e-100)]
    [InlineData(0.1, 0.000523589547612210687, 0.0999975326270850736)]
    [InlineData(1, 0.438259147390354766, 0.779893400376822829)]
    [InlineData(1.4999999, 0.697504998350414504, 0.445261268427783857)] // the method changes at 1.5
    [InlineData(1.5, 0.697504960082093013, 0.445261176039821535)]
    [InlineData(5, 0.499191381917116887, 0.563631188704012231)]
    [InlineData(1000.1, 0.499681761205205698, 0.500004999193200768)]
    [InlineData(10_000_000.3, 0.499999968600171464, 0.500000005221354572)]
    public void FresnelSAndC_WhenComparedWithHighPrecisionValues_KeepTheirDigits(double x, double s, double c)
    {
        // expected values are to 80 digits, from mpmath
        Assert.Equal(1, TrigonometricIntegral.FresnelS(x) / s, 2e-15);
        Assert.Equal(1, TrigonometricIntegral.FresnelC(x) / c, 2e-15);
        Assert.Equal(-TrigonometricIntegral.FresnelS(x), TrigonometricIntegral.FresnelS(-x));
        Assert.Equal(-TrigonometricIntegral.FresnelC(x), TrigonometricIntegral.FresnelC(-x));
    }

    [Fact]
    public void FresnelSAndC_WhenComparedWithTheirAreas_Agree()
    {
        // the first terms by hand: S(x) is close to pi / 6 * x^3, and C(x) to x
        Assert.Equal(Math.PI / 6 * 1e-6, TrigonometricIntegral.FresnelS(0.01), 1e-13);
        Assert.Equal(0.01, TrigonometricIntegral.FresnelC(0.01), 1e-10);

        foreach (var x in new[] { 0.7, 1.4, 1.6, 4 })
        {
            Assert.Equal(
                Integral.Between(t => Math.Sin(Math.PI / 2 * t * t), 0, x), TrigonometricIntegral.FresnelS(x), 1e-12);
            Assert.Equal(
                Integral.Between(t => Math.Cos(Math.PI / 2 * t * t), 0, x), TrigonometricIntegral.FresnelC(x), 1e-12);
        }
    }

    [Fact]
    public void FresnelSAndC_WhenXIsZeroHugeOrNaN_ReturnTheLimitOrThrow()
    {
        Assert.Equal(0, TrigonometricIntegral.FresnelS(0));
        Assert.Equal(0, TrigonometricIntegral.FresnelC(0));
        Assert.Equal(0.5, TrigonometricIntegral.FresnelS(1e200));
        Assert.Equal(-0.5, TrigonometricIntegral.FresnelC(double.NegativeInfinity));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => TrigonometricIntegral.FresnelS(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => TrigonometricIntegral.FresnelC(double.NaN));
    }
}
