using System.Numerics;
using Covary.Numerics.Arithmetic;

namespace Covary.Numerics.Tests.Arithmetic;

public class FractionTests
{
    private static readonly Fraction Half = new(1, 2);
    private static readonly Fraction Third = new(1, 3);

    [Fact]
    public void Arithmetic_WhenFractionsAreSmall_MatchesHandWorking()
    {
        // half of a third is a sixth
        Assert.Equal(new Fraction(1, 6), Half * Third);

        // 3/6 + 2/6 = 5/6 and 3/6 - 2/6 = 1/6
        Assert.Equal(new Fraction(5, 6), Half + Third);
        Assert.Equal(new Fraction(1, 6), Half - Third);

        // two quarters fit in a half, and three thirds make a whole
        Assert.Equal(new Fraction(2, 1), Half / new Fraction(1, 4));
        Assert.Equal(new Fraction(1, 1), Third + Third + Third);
    }

    [Fact]
    public void Arithmetic_WhenMixedWithWholeNumbers_MatchesHandWorking()
    {
        Assert.Equal(new Fraction(2, 3), 1 - Third);
        Assert.Equal(new Fraction(3, 2), 3 * Half);
        Assert.Equal(new Fraction(1, 6), Third / 2);
    }

    [Theory]
    [InlineData(2, 4, 1, 2)]
    [InlineData(6, 3, 2, 1)]
    [InlineData(-2, 4, -1, 2)]
    [InlineData(2, -4, -1, 2)]
    [InlineData(-2, -4, 1, 2)]
    [InlineData(0, -5, 0, 1)]
    public void Constructor_WhenFractionCanBeSimplified_UsesLowestTermsAndPositiveDenominator(
        int numerator, int denominator, int expectedNumerator, int expectedDenominator)
    {
        var fraction = new Fraction(numerator, denominator);

        Assert.Equal(expectedNumerator, fraction.Numerator);
        Assert.Equal(expectedDenominator, fraction.Denominator);
    }

    [Fact]
    public void Add_WhenNumbersOutgrowALong_StaysExact()
    {
        // 1/(k * (k + 1)) = 1/k - 1/(k + 1), so in this sum everything cancels except 1/1 - 1/101 = 100/101
        var sum = new Fraction(0, 1);
        for (var k = 1; k <= 100; k++)
        {
            sum += new Fraction(1, k * (k + 1));
        }

        Assert.Equal(new Fraction(100, 101), sum);

        // the largest long is 9223372036854775807
        Assert.Equal("9223372036854775808", (long.MaxValue + new Fraction(1, 1)).ToString());

        var tiny = new Fraction(1, long.MaxValue);
        Assert.Equal("1/85070591730234615847396907784232501249", (tiny * tiny).ToString());
    }

    [Fact]
    public void Arithmetic_WhenFractionsAreRandom_AgreesWithBigIntegers()
    {
        var random = new Random(1);
        for (var i = 0; i < 2000; i++)
        {
            // a = p / q and b = r / s
            var (p, q) = (RandomInteger(random), RandomInteger(random));
            var (r, s) = (RandomInteger(random), RandomInteger(random));
            var a = new Fraction(p, q);
            var b = new Fraction(r, s);

            AssertIs(p * s + r * q, q * s, a + b);
            AssertIs(p * s - r * q, q * s, a - b);
            AssertIs(p * r, q * s, a * b);
            AssertIs(p * s, q * r, a / b);

            Assert.Equal((a - b).Numerator.Sign, a.CompareTo(b));
        }
    }

    [Fact]
    public void Comparison_WhenFractionsAreClose_OrdersThem()
    {
        // 2/3 = 10/15 and 3/5 = 9/15
        var smaller = new Fraction(3, 5);
        var larger = new Fraction(2, 3);

        Assert.True(smaller < larger && smaller <= larger);
        Assert.False(smaller > larger || smaller >= larger);
        Assert.True(larger <= new Fraction(4, 6) && larger >= new Fraction(4, 6));
        Assert.False(larger < new Fraction(4, 6) || larger > new Fraction(4, 6));

        // below 0 the order turns around: owing 2/3 is worse than owing 3/5
        Assert.True(-larger < -smaller);

        // these two round to the same double
        Assert.True(new Fraction(long.MaxValue - 1, long.MaxValue) < 1);
    }

    [Fact]
    public void ToString_WritesWholeNumbersWithoutADenominator()
    {
        Assert.Equal("5/6", new Fraction(5, 6).ToString());
        Assert.Equal("-1/2", new Fraction(1, -2).ToString());
        Assert.Equal("3", new Fraction(6, 2).ToString());
    }

    [Fact]
    public void FromDouble_WhenGivenATenth_ShowsTheNumberThatIsReallyStored()
    {
        // the denominator is 2^55. A tenth of it is 3602879701896396.8, so the double had to round up to ...397
        Assert.Equal(new Fraction(3602879701896397, BigInteger.Pow(2, 55)), (Fraction)0.1);

        // halves and eighths fit, so these are stored as written: 0.625 = 5/8
        Assert.Equal(new Fraction(5, 8), (Fraction)0.625);
        Assert.Equal(new Fraction(-3, 2), (Fraction)(-1.5));
    }

    [Fact]
    public void FromDouble_ShowsWhyATenthAndTwoTenthsAreNotThreeTenths()
    {
        Assert.Equal(new Fraction(3, 10), new Fraction(1, 10) + new Fraction(2, 10));

        // in steps of 1/2^55, the doubles for 0.1, 0.2 and 0.3 are
        // 3602879701896397, 7205759403792794 and 10808639105689190
        // so the first two add up to one step more than the third
        var step = new Fraction(1, BigInteger.Pow(2, 55));
        Assert.Equal(step, (Fraction)0.1 + (Fraction)0.2 - (Fraction)0.3);

        // doubles near 0.3 are two steps apart, so the sum rounds as well, up to the next double after 0.3
        Assert.Equal(2 * step, (Fraction)(0.1 + 0.2) - (Fraction)0.3);
    }

    [Fact]
    public void FromDecimal_KeepsTheDigitsAsWritten()
    {
        Assert.Equal(new Fraction(1, 10), (Fraction)0.1m);
        Assert.Equal(new Fraction(-5, 4), (Fraction)(-1.250m));

        // the most digits a decimal can hold, all but one of them after the point
        Assert.Equal(
            new Fraction(new BigInteger(decimal.MaxValue), BigInteger.Pow(10, 28)),
            (Fraction)7.9228162514264337593543950335m);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(0.1)]
    [InlineData(-1e-5)]
    [InlineData(double.MaxValue)]
    public void ToDouble_WhenFractionCameFromADouble_ReturnsTheSameDouble(double value)
    {
        Assert.Equal(value, ((Fraction)value).ToDouble());
    }

    [Fact]
    public void ToDouble_WhenNumeratorAndDenominatorFitInADouble_AgreesWithDoubleDivision()
    {
        Assert.Equal(1.0 / 3, Third.ToDouble());

        // a double holds an int exactly, so only the division rounds
        var random = new Random(1);
        for (var i = 0; i < 1000; i++)
        {
            var (numerator, denominator) = (random.Next(int.MinValue, int.MaxValue), random.Next(1, int.MaxValue));
            Assert.Equal((double)numerator / denominator, new Fraction(numerator, denominator).ToDouble());
        }
    }

    [Fact]
    public void ToDouble_WhenNumeratorAndDenominatorAreTooLongForADouble_StillDividesThem()
    {
        // 10^400 is infinity as a double, but this is 1/3 and a tiny bit more
        var huge = BigInteger.Pow(10, 400);

        Assert.Equal(1.0 / 3, new Fraction(huge + 1, 3 * huge).ToDouble(), precision: 15);
        Assert.Equal(-3, new Fraction(-3 * huge, huge + 1).ToDouble(), precision: 14);
        Assert.Equal(double.PositiveInfinity, new Fraction(huge, 1).ToDouble());
    }

    [Fact]
    public void ToDouble_WhenOnlyTheNumeratorIsTooLongForADouble_KeepsTheShortDenominator()
    {
        // a third of 3 * 10^308 is 10^308, which still fits in a double
        var third = new Fraction(3 * BigInteger.Pow(10, 308) + 1, 3);

        Assert.Equal(1, third.ToDouble() / 1e308, precision: 14);
    }

    [Fact]
    public void ToDouble_WhenTheDenominatorIsMuchShorterThanTheNumerator_ReturnsTheirRatio()
    {
        // 4^513 has 309 digits and 3^513 has 245. The expected value is from exact fractions in Python
        var power = new Fraction(-BigInteger.Pow(4, 513), BigInteger.Pow(3, 513));

        Assert.Equal(1, power.ToDouble() / -1.2404289114567552e64, precision: 14);
    }

    [Fact]
    public void Default_IsZero()
    {
        // new arrays are filled with default values
        var zero = default(Fraction);

        Assert.Equal(new Fraction(0, 1), zero);
        Assert.Equal(1, zero.Denominator);
        Assert.Equal(Half, zero + Half);
        Assert.Equal("0", zero.ToString());
    }

    [Fact]
    public void Constructor_WhenDenominatorIsZero_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("denominator", () => new Fraction(1, 0));
    }

    [Fact]
    public void Divide_WhenDivisorIsZero_ThrowsDivideByZeroException()
    {
        Assert.Throws<DivideByZeroException>(() => Half / 0);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void FromDouble_WhenValueIsNotFinite_ThrowsArgumentOutOfRangeException(double value)
    {
        Assert.Throws<ArgumentOutOfRangeException>("value", () => (Fraction)value);
    }

    private static BigInteger RandomInteger(Random random)
    {
        // half are small, so that they often share factors, and half are longer than a long. Never 0
        var size = random.Next(2) == 0 ? random.Next(1, 20) : new BigInteger(random.NextInt64(1, long.MaxValue)) << 33;

        return random.Next(2) == 0 ? size : -size;
    }

    private static void AssertIs(BigInteger numerator, BigInteger denominator, Fraction actual)
    {
        // a / b and c / d are the same number when a * d = c * b
        Assert.Equal(numerator * actual.Denominator, actual.Numerator * denominator);

        Assert.True(actual.Denominator.Sign > 0);
        Assert.Equal(BigInteger.One, BigInteger.GreatestCommonDivisor(actual.Numerator, actual.Denominator));
    }
}
