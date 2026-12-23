using Covary.Numerics.Calculus;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class AiryFunctionTests
{
    [Fact]
    public void AiAndBi_WhenXIsSmall_MatchTheFirstTermsByHand()
    {
        // y'' = x * y gives f = 1 + x^3 / 6 and g = x + x^4 / 12, and the next terms are below 1e-8 at 0.1
        var (f, g) = (1 + 0.001 / 6, 0.1 + 0.0001 / 12);

        Assert.Equal(0.355028054 * f - 0.258819404 * g, AiryFunction.Ai(0.1), 2e-8);
        Assert.Equal(Math.Sqrt(3) * (0.355028054 * f + 0.258819404 * g), AiryFunction.Bi(0.1), 2e-8);
        Assert.Equal(-0.258819403792806798, AiryFunction.AiDerivative(0), 1e-16);
        Assert.Equal(0.448288357353826359, AiryFunction.BiDerivative(0), 1e-15);
    }

    [Theory]
    [InlineData(-1e6, -0.00219126114134305742, 17.7061644851399474, -0.0177061644856877627, -2.19126114576959854)]
    [InlineData(-100, 0.176753393239552878, -0.242297031660583805, 0.0242738876801601316, 1.76759489323406093)]
    [InlineData(-2.5, -0.112325067692966089, 0.678852734264794363, -0.432422471840705293, -0.220420154874629588)]
    [InlineData(-1, 0.535560883292352119, -0.0101605671166452094, 0.103997389496944612, 0.592375626422792351)]
    [InlineData(-0.3, 0.430903095285580856, -0.24054512725815461, 0.477977840109892952, 0.471880216300647918)]
    [InlineData(1, 0.135292416312881416, -0.159147441296793213, 1.20742359495287126, 0.932435933392775633)]
    [InlineData(1.0000001, 0.135292400398137953, -0.159147427767551693, 1.20742368819647069, 0.932436054135145898)]
    [InlineData(5, 0.000108344428136074417, -0.000247413890868462476, 657.792044171171182, 1435.81908021798252)]
    [InlineData(100, 2.63448215208818449e-291, -2.63514036160440993e-290, 6.0412239966702014e+288,
        6.03971274531060291e+289)]
    public void AllFour_WhenComparedWithHighPrecisionValues_KeepTheirDigits(
        double x, double ai, double aiDerivative, double bi, double biDerivative)
    {
        // expected values are to 50 digits, from Python's mpmath. The method changes at -1 and 1
        Assert.Equal(1, AiryFunction.Ai(x) / ai, 5e-14);
        Assert.Equal(1, AiryFunction.AiDerivative(x) / aiDerivative, 5e-14);
        Assert.Equal(1, AiryFunction.Bi(x) / bi, 5e-14);
        Assert.Equal(1, AiryFunction.BiDerivative(x) / biDerivative, 5e-14);
    }

    [Fact]
    public void AllFour_WhenCombined_HaveTheSameWronskianEverywhere()
    {
        // Ai * Bi' - Ai' * Bi does not change with x, because its derivative is Ai * (x * Bi) - (x * Ai) * Bi = 0
        var random = new Random(1);
        for (var i = 0; i < 1_000; i++)
        {
            var x = 130 * random.NextDouble() - 30;
            var wronskian = AiryFunction.Ai(x) * AiryFunction.BiDerivative(x)
                - AiryFunction.AiDerivative(x) * AiryFunction.Bi(x);

            Assert.Equal(1 / Math.PI, wronskian, 2e-14);
        }
    }

    [Fact]
    public void AiAndBi_WhenDifferentiated_GiveTheirDerivatives()
    {
        foreach (var x in new[] { -20, -3, -1, 0.5, 1, 4 })
        {
            Assert.Equal(AiryFunction.AiDerivative(x), Derivative.At(AiryFunction.Ai, x, 0.2), 1e-9);
            Assert.Equal(1, Derivative.At(AiryFunction.Bi, x, 0.2) / AiryFunction.BiDerivative(x), 1e-9);
        }
    }

    [Fact]
    public void Ai_WhenXIsNextToAZero_IsRightToTheHeightOfTheWave()
    {
        // from mpmath, at the double nearest to the first zero
        Assert.Equal(-2.83966966793681332e-16, AiryFunction.Ai(-2.3381074104597674), 1e-15);
    }

    [Fact]
    public void AllFour_WhenXIsFarOut_FadeOrGrowBeyondADouble()
    {
        Assert.Equal(0, AiryFunction.Ai(1e300));
        Assert.Equal(0, AiryFunction.AiDerivative(1e300));
        Assert.Equal(double.PositiveInfinity, AiryFunction.Bi(1e300));
        Assert.Equal(double.PositiveInfinity, AiryFunction.BiDerivative(1e300));

        // the way to the log of Ai that the remarks give
        var z = 2.0 / 3 * Math.Pow(50, 1.5);
        var log = Math.Log(50 / 3.0) / 2 - Math.Log(Math.PI) + BesselFunction.LogK(1.0 / 3, z);
        Assert.Equal(Math.Log(AiryFunction.Ai(50)), log, 1e-11);
    }

    [Fact]
    public void AllFour_WhenThereIsNoAnswer_ThrowArgumentOutOfRangeException()
    {
        foreach (var function in new[]
            { AiryFunction.Ai, AiryFunction.Bi, AiryFunction.AiDerivative, AiryFunction.BiDerivative })
        {
            Assert.Throws<ArgumentOutOfRangeException>("x", () => function(double.NaN));
            Assert.Throws<ArgumentOutOfRangeException>("x", () => function(-1.1e12));
            Assert.Throws<ArgumentOutOfRangeException>("x", () => function(double.PositiveInfinity));
        }
    }
}
