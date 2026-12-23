using Covary.Numerics.Calculus;

namespace Covary.Numerics.Tests.Calculus;

public class IntegralTests
{
    [Fact]
    public void Between_WhenFunctionIsASquare_MatchesHandWorkedArea()
    {
        // x^3 / 3 has slope x^2, so the area from 0 to 1 is 1/3 - 0. Going from right to left makes it negative
        Assert.Equal(1.0 / 3, Integral.Between(x => x * x, 0, 1), 1e-15);
        Assert.Equal(-1.0 / 3, Integral.Between(x => x * x, 1, 0), 1e-15);
    }

    [Fact]
    public void Between_WhenGoingBackwardsAlongACurveThatNeedsShortStrips_FindsTheArea()
    {
        // 2/3 * x^(3/2) has slope root(x), which is infinitely steep at 0
        Assert.Equal(-2.0 / 3, Integral.Between(Math.Sqrt, 1, 0), 1e-10);
    }

    [Fact]
    public void Between_WhenFunctionIsBelowTheAxis_CountsAreaAsNegative()
    {
        // -cos(x) has slope sin(x). One arch from 0 to pi is 1 + 1 = 2, and the next one is upside down
        Assert.Equal(2, Integral.Between(Math.Sin, 0, Math.PI), 2e-10);
        Assert.Equal(-2, Integral.Between(Math.Sin, Math.PI, 2 * Math.PI), 2e-10);
        Assert.Equal(0, Integral.Between(Math.Sin, 0, 2 * Math.PI), 4e-10);
    }

    [Fact]
    public void Between_WhenNoFormulaGivesTheArea_AgreesWithReferenceValues()
    {
        // expected values are from Python's mpmath, worked out to 30 digits
        Assert.Equal(0.746824132812427025, Integral.Between(x => Math.Exp(-x * x), 0, 1), 1e-10);
        Assert.Equal(1.56222546688905629, Integral.Between(x => x == 0 ? 1 : Math.Sin(x) / x, 0, 100), 1e-9);
    }

    [Fact]
    public void Between_WhenFunctionIsAPolynomialUpToDegree9_IsExact()
    {
        // from 0 to 1 the area under x^n is 1 / (n + 1)
        for (var n = 0; n <= 9; n++)
        {
            Assert.Equal(1.0 / (n + 1), Integral.Between(x => Math.Pow(x, n), 0, 1), 1e-15);
        }
    }

    [Fact]
    public void Between_WhenCurveIsSmooth_NeedsFewPoints()
    {
        var calls = 0;
        var area = Integral.Between(
            x =>
            {
                calls++;
                return Math.Exp(x);
            }, 0, 1);

        // e^x is its own slope. 10 strips and their 20 halves have 7 points each, and both ends are looked at before
        Assert.Equal(Math.E - 1, area, 1e-15);
        Assert.Equal(30 * 7 + 2, calls);
    }

    [Fact]
    public void Between_WhenFunctionHasACornerOrAJumpAnywhere_FindsTheArea()
    {
        // for the corner two triangles, c^2 / 2 and (1 - c)^2 / 2, and for the jump a rectangle
        var random = new Random(1);
        for (var i = 0; i < 2_000; i++)
        {
            var c = random.NextDouble();

            Assert.Equal((c * c + (1 - c) * (1 - c)) / 2, Integral.Between(x => Math.Abs(x - c), 0, 1), 1e-10);
            Assert.Equal(1 - c, Integral.Between(x => x < c ? 0 : 1, 0, 1), 1.5e-10);
        }
    }

    [Fact]
    public void Between_WhenAnInnerRangeShrinksToAFewDoubles_FindsTheArea()
    {
        // the inner integral is 1 - x, so this is the area under (1 - x)^0.7, which is 1 / 1.7
        // near x = 1 the inner range has fewer doubles than there are strips
        var area = Integral.Between(x => Math.Pow(1 - x, -0.3) * Integral.Between(_ => 1, x, 1), 0, 1);

        Assert.Equal(1 / 1.7, area, tolerance: 1e-10);
    }

    [Fact]
    public void Between_WhenFunctionHasNoValuePastTheEnd_StaysInsideTheRange()
    {
        // in doubles, -5 + (0.2 - -5) is just above 0.2, where this has no value
        // turned around it is root(x) from 0 to 5.2, and 2/3 * x^(3/2) has slope root(x)
        Assert.Equal(2.0 / 3 * Math.Pow(5.2, 1.5), Integral.Between(x => Math.Sqrt(0.2 - x), -5, 0.2), 8e-10);
    }

    [Fact]
    public void Between_WhenAreaIsInANarrowPeak_FindsIt()
    {
        // the area under this bell is root(2 * pi), and nearly all of it is within 10 of 7
        var area = Integral.Between(x => Math.Exp(-(x - 7) * (x - 7) / 2), -1000, 1000);

        Assert.Equal(Math.Sqrt(2 * Math.PI), area, 1e-9);
    }

    [Theory]
    [InlineData(0.53122036)]
    [InlineData(0.5 + 0.0125 * 1.248814387914277, 0.54)]
    public void Between_WhenACornerFoolsBothEstimatesOfAStrip_FindsTheArea(params double[] corners)
    {
        // the first is 0.2488 of the way from the middle to the edge of the strip from 0.5 to 0.55, and the second of
        // the strip from 0.5 to 0.525, while the corner at 0.54 makes the other half look worse
        double Area(double c) => (c * c + (1 - c) * (1 - c)) / 2;

        Assert.Equal(corners.Sum(Area), Integral.Between(x => corners.Sum(c => Math.Abs(x - c)), 0, 1), 1e-10);
    }

    [Fact]
    public void Between_WhenWaveRepeatsManyTimes_DoesNotMistakeItForAFlatLine()
    {
        // sin^2 spends as much time above 1/2 as below it. The first is at the same height at every edge of a strip
        Assert.Equal(0.5, Integral.Between(x => Math.Pow(Math.Sin(20 * Math.PI * x), 2), 0, 1), 1e-10);
        Assert.Equal(0.5, Integral.Between(x => Math.Pow(Math.Sin(92 * Math.PI * x), 2), 0, 1), 1e-10);

        // up and down about 1600 times, and ever faster towards the start. From Python's mpmath, with 30 digits
        Assert.Equal(0.504067071429092712, Integral.Between(x => Math.Sin(1 / x), 1e-4, 1), 1e-10);
    }

    [Fact]
    public void Between_WhenFunctionIsInfiniteInsideTheRange_ThrowsCalculationException()
    {
        // tan(x) is infinite at pi / 2, which is not a double, so no point lands on it
        var error = Assert.Throws<CalculationException>(() => Integral.Between(x => Math.Pow(Math.Tan(x), 2), 0, 2));
        Assert.Contains("near 1.570796", error.Message);
        Assert.Contains("Split the range at that point", error.Message);

        // the same from the other side, where doubles are far closer together at the end than at pi / 2
        var backwards = Assert.Throws<CalculationException>(
            () => Integral.Between(x => Math.Pow(Math.Tan(x), 2), 2, 0));
        Assert.Contains("near 1.570796", backwards.Message);

        // doubles go as close to 0 as 1e-300, so this has to stop long before it runs out of them
        var nearZero = Assert.Throws<CalculationException>(() => Integral.Between(x => 1 / (x * x), -1, 2));
        Assert.Contains("does not converge near", nearZero.Message);
    }

    [Fact]
    public void Between_WhenFunctionNeverSettles_ThrowsCalculationException()
    {
        // 1 / |x| has no area at 0
        var infinite = Assert.Throws<CalculationException>(() => Integral.Between(x => 1 / Math.Abs(x - 0.37), 0, 1));
        Assert.Contains("near 0.3", infinite.Message);

        // a float has only 7 digits, so close up this curve is a staircase
        var error = Assert.Throws<CalculationException>(() => Integral.Between(x => MathF.Sin((float)x), 0, 1));

        Assert.Contains("did not converge", error.Message);
        Assert.Contains("Use a shorter range, or if f calculates in float, use double", error.Message);
    }

    [Fact]
    public void Between_WhenHeightsAreTooLargeToAddUp_ThrowsCalculationException()
    {
        // the largest double is about 1.8e308, and the two ends of a strip add up to more
        var error = Assert.Throws<CalculationException>(() => Integral.Between(_ => 1e308, 0, 1));

        Assert.Contains("too large", error.Message);
    }

    [Fact]
    public void Between_WhenAnEndIsNaN_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("from", () => Integral.Between(Math.Exp, double.NaN, 0));
        Assert.Throws<ArgumentOutOfRangeException>("to", () => Integral.Between(Math.Exp, 0, double.NaN));
    }
}
