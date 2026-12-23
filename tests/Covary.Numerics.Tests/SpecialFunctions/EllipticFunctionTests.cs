using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class EllipticFunctionTests
{
    [Theory]
    [InlineData(0.75)]
    [InlineData(-3)]
    public void Jacobi_WhenUIsAHalfOrAWholeQuarterPeriod_MatchesTheFormulas(double m)
    {
        // with p = root(1 - m), here 1/2 and 2: at u = K the angle is a right one, so sn = 1, cn = 0 and dn = p
        var p = Math.Sqrt(1 - m);
        var quarter = EllipticIntegral.K(m);
        AssertClose((1, 0, p), EllipticFunction.Jacobi(quarter, m), 1e-15);

        // half way, sn^2 = 1 / (1 + p) and dn^2 = p
        var half = (1 / Math.Sqrt(1 + p), Math.Sqrt(p / (1 + p)), Math.Sqrt(p));
        AssertClose(half, EllipticFunction.Jacobi(quarter / 2, m), 1e-15);

        // a whole period later all three are the same, and at -u only sn changes its sign
        AssertClose(half, EllipticFunction.Jacobi(4.5 * quarter, m), 4e-15);
        AssertClose((-half.Item1, half.Item2, half.Item3), EllipticFunction.Jacobi(-quarter / 2, m), 1e-15);
    }

    [Fact]
    public void Jacobi_WhenMIsZeroOrOne_IsASineOrATanh()
    {
        AssertClose((Math.Sin(2), Math.Cos(2), 1), EllipticFunction.Jacobi(2, 0), 1e-15);
        AssertClose((Math.Tanh(2), 1 / Math.Cosh(2), 1 / Math.Cosh(2)), EllipticFunction.Jacobi(2, 1), 1e-15);
        Assert.Equal((1, 0, 0), EllipticFunction.Jacobi(1000, 1));
    }

    [Theory]
    [InlineData(1e-100, 0.5, 1e-100, 1, 1)]
    [InlineData(1, 0.5, 0.803001824895643888, 0.595976567672140674, 0.823161001631596269)]
    [InlineData(-2.5, 0.9999, -0.986637291400349261, 0.162932057061163685, 0.163230513485256395)]
    [InlineData(19, 0.9999999999999999, 0.999999999999999962, 8.72865337485695135e-9, 1.36825323752921298e-8)]
    [InlineData(20, 0.9999999999999999, 0.999999999999999997, -2.61071238875678465e-9, 1.08553268785110202e-8)]
    [InlineData(3, -3, -0.897270340770733481, -0.441481523478810848, 1.8480482118387725)]
    [InlineData(1e-4, -1e10, 0.109799386019450991, 0.993953768959981151, 10979.9386474826943)]
    public void Jacobi_WhenComparedWithHighPrecisionValues_KeepsItsDigits(
        double u, double m, double sn, double cn, double dn)
    {
        // expected values are to 60 digits, from Python's mpmath, by the angles of Abramowitz and Stegun (16.4)
        var actual = EllipticFunction.Jacobi(u, m);

        Assert.Equal(1, actual.Sn / sn, 2e-14);
        Assert.Equal(1, actual.Cn / cn, 1e-13);
        Assert.Equal(1, actual.Dn / dn, 2e-14);
    }

    [Fact]
    public void Jacobi_WhenUIsLarge_LosesNoMoreThanASine()
    {
        // from mpmath, as above. Rounding 1000 as a double already allows an error of 1e-13
        var expected = (-0.770450078649177616, 0.63750033436028567, 0.906599141237649096);

        AssertClose(expected, EllipticFunction.Jacobi(1000, 0.3), 1e-12);
    }

    [Fact]
    public void Jacobi_WhenMIsRandom_UndoesF()
    {
        var random = new Random(1);
        for (var i = 0; i < 1000; i++)
        {
            var m = 1 - Math.Pow(10, 12 * random.NextDouble() - 6);
            var angle = Math.PI * (random.NextDouble() - 0.5);
            var (sn, cn, dn) = EllipticFunction.Jacobi(EllipticIntegral.F(angle, m), m);

            // near the ends F is steep and its error grows, but not the other way round
            Assert.Equal(Math.Sin(angle), sn, 1e-14);
            Assert.Equal(Math.Cos(angle), cn, 1e-14);
            Assert.Equal(1, dn / Math.Sqrt(cn * cn + (1 - m) * sn * sn), 1e-13);
        }
    }

    [Fact]
    public void Jacobi_WhenAPendulumSwingsFar_FollowsItsEquation()
    {
        // angle'' = -g / l * sin(angle), let go at 90 degrees. With m = sin(45 degrees)^2, the energy gives
        // sin(angle / 2) = root(m) * cn / dn at u = time * root(g / l)
        var swing = DifferentialEquation.SolveAdaptively(
            (_, y) => [y[1], -9.81 * Math.Sin(y[0])], initial: [Math.PI / 2, 0], range: (0, 0.5), tolerance: 1e-11);

        var (_, cn, dn) = EllipticFunction.Jacobi(0.5 * Math.Sqrt(9.81), squaredModulus: 0.5);

        Assert.Equal(swing.Values[^1][0], 2 * Math.Asin(Math.Sqrt(0.5) * cn / dn), 1e-9);
    }

    [Theory]
    [InlineData(1.0000001)]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void Jacobi_WhenMIsOutOfRange_ThrowsArgumentOutOfRangeException(double m)
    {
        Assert.Throws<ArgumentOutOfRangeException>("squaredModulus", () => EllipticFunction.Jacobi(1, m));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Jacobi_WhenUIsNotFinite_ThrowsArgumentOutOfRangeException(double u)
    {
        Assert.Throws<ArgumentOutOfRangeException>("u", () => EllipticFunction.Jacobi(u, 0.5));
    }

    private static void AssertClose(
        (double Sn, double Cn, double Dn) expected, (double Sn, double Cn, double Dn) actual, double tolerance)
    {
        Assert.Equal(expected.Sn, actual.Sn, tolerance);
        Assert.Equal(expected.Cn, actual.Cn, tolerance);
        Assert.Equal(expected.Dn, actual.Dn, tolerance);
    }
}
