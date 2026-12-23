using Covary.Numerics.Calculus;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class EllipticIntegralTests
{
    [Fact]
    public void KAndE_WhenMIsSmall_MatchTheFirstTermsByHand()
    {
        // 1 / root(1 - m * s^2) = 1 + m * s^2 / 2 + 3 / 8 * m^2 * s^4 + ..., where s is sin(t)
        // from 0 to pi / 2 the mean of s^2 is 1/2, and that of s^4 is 3/8
        // so K = pi / 2 * (1 + m / 4 + 9 / 64 * m^2 + ...), and E = pi / 2 * (1 - m / 4 - 3 / 64 * m^2 - ...)
        // at m = 0.1 the next terms are 1e-4 and 2e-5
        Assert.Equal(1.02640625 * Math.PI / 2, EllipticIntegral.K(0.1), 2e-4);
        Assert.Equal(0.97453125 * Math.PI / 2, EllipticIntegral.E(0.1), 4e-5);
    }

    [Theory]
    [InlineData(-1e300, 3.46774058310226734e-148, 1e150)]
    [InlineData(-1e10, 0.000128992198257926385, 100000.000066996099)]
    [InlineData(-3, 1.07825782374982162, 2.42211205513691905)]
    [InlineData(0, 1.57079632679489662, 1.57079632679489662)]
    [InlineData(0.5, 1.85407467730137192, 1.3506438810476755)] // for k = 0.5 they are 1.6858 and 1.4675
    [InlineData(0.75, 2.15651564749964324, 1.21105602756845952)]
    [InlineData(0.999, 4.84113256055029659, 1.00217079083444517)]
    [InlineData(0.99999999999999989, 19.7546946459584418, 1.00000000000000107)] // the last double below 1
    public void KAndE_WhenComparedWithHighPrecisionValues_KeepTheirDigits(double m, double k, double e)
    {
        // expected values are to 50 digits, from Python's mpmath, whose ellipk and ellipe take m too
        Assert.Equal(1, EllipticIntegral.K(m) / k, 2e-15);
        Assert.Equal(1, EllipticIntegral.E(m) / e, 1e-14);
    }

    [Theory]
    [InlineData(1e-100, 0.5, 1e-100, 1e-100)]
    [InlineData(1, 0.5, 1.08321677284516875, 0.927329883624440067)]
    [InlineData(1.5, 0.9999, 3.33581380902652036, 0.997612026759182582)]
    [InlineData(1.5707963, 0.999999999999, 15.1750239924827226, 1.00000000000732395)]
    [InlineData(1.57, -1e10, 0.000128984234989136185, 99920.3673959187912)]
    [InlineData(-0.7, -20, -0.421976068798885855, -1.31779750198217914)]
    [InlineData(1.2, 1, 1.67369924955824293, 0.932039085967226334)]
    [InlineData(4.71238898038469, 0.9, 7.7342763400445193, 3.31432419811221987)] // 3 / 2 * pi, between two half turns
    [InlineData(-1.5707963267948983, 0.9999999999999998, -19.4081211707785265, -1.0000000000000021)]
    [InlineData(3.141592653589793, -2e293, 8.41641318724917639e-145, 8.94427190999915845e146)]
    [InlineData(20.420352248333657, 0.9999999999999998, 252.305573789609369, 13.0000000000000273)]
    [InlineData(10, 0.3, 10.8678486459883213, 9.23836914706168796)]
    public void FAndE_WhenGivenAnAngle_KeepTheirDigits(double angle, double m, double f, double e)
    {
        // from mpmath, as above
        Assert.Equal(1, EllipticIntegral.F(angle, m) / f, 3e-15);
        Assert.Equal(1, EllipticIntegral.E(angle, m) / e, 3e-14);
    }

    [Fact]
    public void E_WhenAnEllipseIsTurned_GivesTheSameLength()
    {
        // with the half-axes 2 and 1, m is 1 - (1 / 2)^2. The other way round it is 1 - (2 / 1)^2 = -3
        // Ramanujan's formula, 3 * (a + b) - root((3 * a + b) * (a + 3 * b)) = 9 - root(35), gives 9.6884 without any E
        var ramanujan = Math.PI * (9 - Math.Sqrt(35));

        Assert.Equal(ramanujan, 4 * 2 * EllipticIntegral.E(0.75), 5e-4);
        Assert.Equal(9.6884482205476762, 4 * 2 * EllipticIntegral.E(0.75), 1e-14);
        Assert.Equal(9.6884482205476762, 4 * 1 * EllipticIntegral.E(-3), 1e-14);
    }

    [Theory]
    [InlineData(1e-10, 12.8992198263875995)]
    [InlineData(1e-100, 116.515549010822175)]
    [InlineData(1e-300, 346.774058310226743)]
    public void K_WhenMIsTooCloseToOneForADouble_CanStartFromOneMinusM(double p, double expected)
    {
        // from mpmath's ellipk(1 - p), with 700 digits. 1 - 1e-100 is 1 as a double
        Assert.Equal(1, EllipticIntegral.K(1 - 1 / p) / Math.Sqrt(p) / expected, 2e-15);
    }

    [Fact]
    public void KAndE_WhenMIsRandom_FollowGaussAndLegendre()
    {
        var random = new Random(1);
        for (var i = 0; i < 1000; i++)
        {
            var m = random.NextDouble();
            var (k, e) = (EllipticIntegral.K(m), EllipticIntegral.E(m));
            var (otherK, otherE) = (EllipticIntegral.K(1 - m), EllipticIntegral.E(1 - m));

            // Gauss: K is pi / 2 divided by the number where two means of 1 and root(1 - m) meet
            var (a, b) = (1.0, Math.Sqrt(1 - m));
            for (var step = 0; step < 8; step++)
            {
                (a, b) = ((a + b) / 2, Math.Sqrt(a * b));
            }

            Assert.Equal(1, k * a / (Math.PI / 2), 5e-15);

            // Legendre: this mix of all four is pi / 2 for every m
            Assert.Equal(Math.PI / 2, e * otherK + otherE * k - k * otherK, 5e-14);
        }
    }

    [Fact]
    public void FAndE_WhenDifferentiated_GiveTheCurveAboveTheArea()
    {
        // angles up to 20, so that half turns are crossed too
        var random = new Random(1);
        for (var i = 0; i < 100; i++)
        {
            var angle = 40 * random.NextDouble() - 20;
            var m = 2 * random.NextDouble() - 1.1;
            var root = Math.Sqrt(1 - m * Math.Pow(Math.Sin(angle), 2));

            Assert.Equal(1 / root, Derivative.At(t => EllipticIntegral.F(t, m), angle, 0.1), 1e-8);
            Assert.Equal(root, Derivative.At(t => EllipticIntegral.E(t, m), angle, 0.1), 1e-8);
        }
    }

    [Fact]
    public void All_WhenMIsOne_AreInfiniteOrASine()
    {
        // root(1 - sin(t)^2) is |cos(t)|, with an area of sin(t) up to pi / 2, and 2 more for each half turn
        Assert.Equal(1, EllipticIntegral.E(1));
        Assert.Equal(Math.Sin(0.5), EllipticIntegral.E(0.5, 1), 1e-15);
        Assert.Equal(2 + Math.Sin(0.5), EllipticIntegral.E(Math.PI + 0.5, 1), 1e-15);

        // 1 / cos(t) has the area atanh(sin(t)), which has no end at pi / 2
        Assert.Equal(Math.Atanh(Math.Sin(-0.5)), EllipticIntegral.F(-0.5, 1), 1e-15);
        Assert.Throws<ArgumentOutOfRangeException>("squaredModulus", () => EllipticIntegral.K(1));
        Assert.Throws<ArgumentOutOfRangeException>("angle", () => EllipticIntegral.F(Math.PI / 2, 1));
        Assert.Throws<ArgumentOutOfRangeException>("angle", () => EllipticIntegral.F(-4, 1));
    }

    [Theory]
    [InlineData(1.0000001)]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void All_WhenMIsOutOfRange_ThrowArgumentOutOfRangeException(double m)
    {
        Assert.Throws<ArgumentOutOfRangeException>("squaredModulus", () => EllipticIntegral.K(m));
        Assert.Throws<ArgumentOutOfRangeException>("squaredModulus", () => EllipticIntegral.E(m));
        Assert.Throws<ArgumentOutOfRangeException>("squaredModulus", () => EllipticIntegral.F(0.1, m));
        Assert.Throws<ArgumentOutOfRangeException>("squaredModulus", () => EllipticIntegral.E(0.1, m));
    }

    [Fact]
    public void FAndE_WhenTheAngleIsNotFinite_ThrowArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("angle", () => EllipticIntegral.F(double.NaN, 0.5));
        Assert.Throws<ArgumentOutOfRangeException>("angle", () => EllipticIntegral.E(double.PositiveInfinity, 0.5));
    }
}
