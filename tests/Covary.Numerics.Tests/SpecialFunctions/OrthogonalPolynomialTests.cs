using Covary.Numerics.Arithmetic;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.SpecialFunctions;
using static Covary.Numerics.Arithmetic.WholeNumbers;
using static Covary.Numerics.SpecialFunctions.OrthogonalPolynomial;

namespace Covary.Numerics.Tests.SpecialFunctions;

public class OrthogonalPolynomialTests
{
    [Fact]
    public void All_WhenTheDegreeIsSmall_MatchTheirFormulasByHand()
    {
        // P_2 = (3x^2 - 1) / 2 and P_3 = (5x^3 - 3x) / 2, at x = 3
        Assert.Equal([1, 3, 13, 63], FirstFour(Legendre));

        // T_2 = 2x^2 - 1 and T_3 = 4x^3 - 3x
        Assert.Equal([1, 3, 17, 99], FirstFour(Chebyshev));

        // H_1 = 2x, H_2 = 4x^2 - 2 and H_3 = 8x^3 - 12x
        Assert.Equal([1, 6, 34, 180], FirstFour(Hermite));

        // L_1 = 1 - x, L_2 = (x^2 - 4x + 2) / 2 and L_3 = (-x^3 + 9x^2 - 18x + 6) / 6
        Assert.Equal([1, -2, -0.5, 1], FirstFour(Laguerre));

        double[] FirstFour(Func<int, double, double> family) =>
            [family(0, 3), family(1, 3), family(2, 3), family(3, 3)];
    }

    [Fact]
    public void Hermite_WhenScaled_GivesTheOneOfTheProbabilists()
    {
        // He_3(x) = x^3 - 3x, which is 2 at x = 2
        Assert.Equal(2, Math.Pow(2, -3 / 2.0) * Hermite(3, 2 / Math.Sqrt(2)), 1e-14);
    }

    [Fact]
    public void LegendreAndChebyshev_WhenXIsAnEnd_AreOneOrMinusOne()
    {
        foreach (var family in new[] { Legendre, Chebyshev })
        {
            Assert.Equal(1, family(1000, 1));
            Assert.Equal(1, family(1000, -1));
            Assert.Equal(-1, family(1001, -1));
        }
    }

    [Fact]
    public void All_WhenXIsZero_AreTheirConstantTerms()
    {
        Assert.Equal(3 / 8.0, Legendre(4, 0)); // (35x^4 - 30x^2 + 3) / 8
        Assert.Equal(1, Chebyshev(4, 0)); // 8x^4 - 8x^2 + 1
        Assert.Equal(12, Hermite(4, 0)); // 16x^4 - 48x^2 + 12
        Assert.Equal(1, Laguerre(1000, 0));

        // an odd degree has only odd powers. 0 can be -0, which equals 0 but prints differently
        Assert.Equal("0, 0, 0", $"{Legendre(3, 0)}, {Chebyshev(3, 0)}, {Hermite(3, 0)}");
    }

    [Fact]
    public void All_WhenComparedWithTheirSumsInFractions_Agree()
    {
        // the sums of the textbooks, which do not use the recurrence
        var random = new Random(1);
        for (var i = 0; i < 50; i++)
        {
            var n = random.Next(30);
            var x = random.Next(-64, 65) / 64.0;
            var exact = (Fraction)x;

            // P_n = sum of (-1)^k * C(n, k) * C(2n - 2k, n) * x^(n - 2k) / 2^n
            var legendre = Sum(n / 2, k =>
                new Fraction(Sign(k) * Combinations(n, k) * Combinations(2 * n - 2 * k, n), 1)
                * Power(exact, n - 2 * k) / Power(2, n));
            Assert.Equal(legendre.ToDouble(), Legendre(n, x), 1e-13);

            // T_n = sum of C(n, 2k) * (x^2 - 1)^k * x^(n - 2k), from the real part of (cos(t) + i * sin(t))^n
            var chebyshev = Sum(n / 2, k =>
                new Fraction(Combinations(n, 2 * k), 1) * Power(exact * exact - 1, k) * Power(exact, n - 2 * k));
            Assert.Equal(chebyshev.ToDouble(), Chebyshev(n, x), 1e-13);

            // H_n = sum of (-1)^k * n! / (k! * (n - 2k)!) * (2x)^(n - 2k)
            var hermite = Sum(n / 2, k =>
                new Fraction(Sign(k) * Factorial(n), Factorial(k) * Factorial(n - 2 * k))
                * Power(2 * exact, n - 2 * k));
            Assert.Equal(hermite.ToDouble(), Hermite(n, x), 1e-14 * SizeOfHermite(n, x));

            // L_n = sum of C(n, k) * (-x)^k / k!
            var laguerre = Sum(n, k => new Fraction(Combinations(n, k), Factorial(k)) * Power(-exact, k));
            Assert.Equal(laguerre.ToDouble(), Laguerre(n, x), 1e-13 * Math.Max(1, laguerre.ToDouble()));
        }
    }

    [Theory]
    [InlineData(50, 0.3, 0.109110515747147955, 0.890054977850745093)]
    [InlineData(1000, 0.999999, 0.558749104423830405, 0.155943578335929521)] // where rounding costs most
    [InlineData(20, -3, 260543813797441, 1023286908188737)]
    public void LegendreAndChebyshev_WhenComparedWithHighPrecisionValues_KeepTheirDigits(
        int degree, double x, double legendre, double chebyshev)
    {
        // expected values are from Python's mpmath, which does not use the recurrence
        var error = 1e-16 * degree * degree;
        Assert.Equal(legendre, Legendre(degree, x), error * Math.Max(1, legendre));
        Assert.Equal(chebyshev, Chebyshev(degree, x), error * Math.Max(1, chebyshev));
    }

    [Theory]
    [InlineData(50, 0.3, 2.03496610430404738e39)]
    [InlineData(50, -12, 5.17465521697832277e66)]
    [InlineData(250, 1.5, 2.8248599882561417e283)]
    public void Hermite_WhenComparedWithHighPrecisionValues_KeepsItsDigits(int degree, double x, double expected)
    {
        // from mpmath, as above
        Assert.Equal(expected, Hermite(degree, x), 1e-14 * SizeOfHermite(degree, x));
    }

    [Theory]
    [InlineData(50, 0.3, 0.254336790549812675)]
    [InlineData(1000, 30, 134215.93297170963)]
    [InlineData(50, -3, 937650682.873392396)]
    public void Laguerre_WhenComparedWithHighPrecisionValues_KeepsItsDigits(int degree, double x, double expected)
    {
        // from mpmath, as above
        var size = x > 0 ? Math.Exp(x / 2) : expected;
        Assert.Equal(expected, Laguerre(degree, x), 1e-16 * degree * degree * size);
    }

    [Fact]
    public void Chebyshev_WhenXIsACosine_IsTheCosineOfDegreeTimesTheAngle()
    {
        var random = new Random(1);
        for (var i = 0; i < 100; i++)
        {
            var degree = random.Next(1, 3000);
            var angle = Math.PI * random.NextDouble();

            // rounding x moves the angle by up to 1e-16 / sin(angle), and the cosine by degree times that
            var error = 1e-16 * degree * degree + 2e-16 * degree / Math.Sin(angle);
            Assert.Equal(Math.Cos(degree * angle), Chebyshev(degree, Math.Cos(angle)), error);
        }
    }

    [Fact]
    public void All_WhenMultipliedByAnotherOfTheirFamily_HaveAnIntegralOfZero()
    {
        // the last argument is the integral of the square, from the table 22.2 of Abramowitz and Stegun
        const double Infinity = double.PositiveInfinity;
        AssertOrthogonal(Legendre, _ => 1, -1, 1, n => 2 / (2.0 * n + 1));
        AssertOrthogonal(
            Hermite, x => Math.Exp(-x * x), -Infinity, Infinity,
            n => Math.Pow(2, n) * (double)Factorial(n) * Math.Sqrt(Math.PI));
        AssertOrthogonal(Laguerre, x => Math.Exp(-x), 0, Infinity, _ => 1);

        // with x = cos(t), the weight goes away: dx / root(1 - x^2) is -dt
        AssertOrthogonal(
            (n, t) => Chebyshev(n, Math.Cos(t)), _ => 1, 0, Math.PI, n => n == 0 ? Math.PI : Math.PI / 2);
    }

    [Fact]
    public void Chebyshev_WhenItFitsAHighDegree_GivesCoefficientsWherePowersDoNot()
    {
        const int Columns = 61;
        var x = Enumerable.Range(0, 400).Select(i => -1 + 2 * i / 399.0).ToArray();
        var coefficients = Vector<double>.Create(Columns, n => 1 / (n + 1.0));

        var rows = Matrix<double>.Create(x.Length, Columns, (i, n) => Chebyshev(n, x[i]));
        var fitted = Qr<double>.Factorize(rows).SolveClosest(rows * coefficients);
        Assert.All(Enumerable.Range(0, Columns), n => Assert.Equal(coefficients[n], fitted[n], 1e-13));

        var powers = Matrix<double>.Create(x.Length, Columns, (i, n) => Math.Pow(x[i], n));
        Assert.Throws<CalculationException>(() => Qr<double>.Factorize(powers).SolveClosest(rows * coefficients));
    }

    [Fact]
    public void All_WhenTheAnswerIsTooLarge_AreInfinityWithTheRightSign()
    {
        // from mpmath: H_268(0) is 4.6e307, H_270(0) is -2.5e310 and L_1000(-200) is 2.8e346
        Assert.Equal(1, Hermite(268, 0) / 4.60257845583562424e307, 1e-13);
        Assert.Equal(double.NegativeInfinity, Hermite(270, 0));
        Assert.Equal(0, Hermite(271, 0));
        Assert.Equal(double.PositiveInfinity, Laguerre(1000, -200));

        // far out, only the highest power counts
        foreach (var family in new[] { Legendre, Chebyshev, Hermite })
        {
            foreach (var x in new[] { 2, 1e100, 1e300 })
            {
                Assert.Equal(double.PositiveInfinity, family(1000, -x));
                Assert.Equal(double.NegativeInfinity, family(1001, -x));
            }
        }
    }

    [Fact]
    public void All_WhenAnArgumentHasNoMeaning_Throw()
    {
        foreach (var family in new[] { Legendre, Chebyshev, Hermite, Laguerre })
        {
            Assert.Throws<ArgumentOutOfRangeException>("degree", () => family(-1, 0));
            Assert.Throws<ArgumentOutOfRangeException>("x", () => family(2, double.NaN));
            Assert.Throws<ArgumentOutOfRangeException>("x", () => family(2, double.PositiveInfinity));
        }
    }

    private static void AssertOrthogonal(
        Func<int, double, double> family, Func<double, double> weight, double from, double to,
        Func<int, double> integralOfSquare)
    {
        for (var m = 0; m < 5; m++)
        {
            for (var n = 0; n <= m; n++)
            {
                var integral = Integral.Between(x => family(m, x) * family(n, x) * weight(x), from, to);
                Assert.Equal(m == n ? integralOfSquare(n) : 0, integral, 1e-7);
            }
        }
    }

    /// <summary>root(2^n * n!) * exp(x^2 / 2), about the largest that H_n is near x.</summary>
    private static double SizeOfHermite(int n, double x) =>
        Math.Exp((n * Math.Log(2) + GammaFunction.Log(n + 1) + x * x) / 2);

    private static Fraction Sum(int last, Func<int, Fraction> term) =>
        Enumerable.Range(0, last + 1).Select(term).Aggregate((sum, next) => sum + next);

    private static Fraction Power(Fraction x, int power) =>
        Enumerable.Repeat(x, power).Aggregate((Fraction)1, (product, next) => product * next);

    private static int Sign(int k) => k % 2 == 0 ? 1 : -1;
}
