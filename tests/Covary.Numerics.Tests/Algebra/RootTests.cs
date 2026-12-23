using Covary.Numerics.Algebra;

namespace Covary.Numerics.Tests.Algebra;

public class RootTests
{
    [Fact]
    public void Between_WhenFunctionIsASquareMinusTwo_FindsRootTwo()
    {
        // 1^2 - 2 is below 0 and 2^2 - 2 is above it, so root(2) is in between. The order of the ends does not matter
        Assert.Equal(Math.Sqrt(2), Root.Between(x => x * x - 2, 1, 2), 1e-15);
        Assert.Equal(Math.Sqrt(2), Root.Between(x => x * x - 2, 2, 1), 1e-15);
    }

    [Fact]
    public void Between_WhenNoSimpleFormulaGivesTheRoot_AgreesWithReferenceValues()
    {
        // expected values are from Python's mpmath, worked out to 30 digits
        Assert.Equal(0.739085133215160642, Root.Between(x => Math.Cos(x) - x, 0, 1), 1e-15);
        Assert.Equal(2.09455148154232659, Root.Between(x => x * x * x - 2 * x - 5, 0, 1000), 1e-15);
    }

    [Fact]
    public void Between_WhenRootIsTiny_KeepsItsDigits()
    {
        // e^(1e20 * x) = 2 at x = log(2) / 1e20
        var root = Root.Between(x => Math.Exp(1e20 * x) - 2, 0, 1e-18);

        Assert.Equal(1, root / (Math.Log(2) / 1e20), 1e-15);
    }

    [Fact]
    public void Between_WhenAnEndIsARoot_ReturnsIt()
    {
        Assert.Equal(1, Root.Between(x => x - 1, 1, 2));
        Assert.Equal(1, Root.Between(x => 1 - x, 0, 1));
    }

    [Fact]
    public void Between_WhenThereAreSeveralRoots_FindsOneOfThem()
    {
        var root = Root.Between(x => (x - 1) * (x - 2) * (x - 3), 0, 5);

        Assert.Contains(Math.Round(root, 12), new double[] { 1, 2, 3 });
    }

    [Fact]
    public void Between_WhenCurveIsVerticalAtItsRoot_DoesNotMistakeItForAJump()
    {
        // no double is exactly root(2), and the cube root turns the 4e-16 that is left into 8e-6
        Assert.Equal(Math.Sqrt(2), Root.Between(x => Math.Cbrt(x * x - 2), 1, 2), 1e-15);

        // steep below the root only, which leaves about -0.04 there. That is a small share of the -1e14 at 1
        Assert.Equal(Math.Sqrt(2), Root.Between(x => (x * x - 2) * (x * x < 2 ? 1e14 : 1), 1, 2), 1e-15);
    }

    [Fact]
    public void Between_WhenBothEndsAreFlat_DoesNotMistakeTheRootForAJump()
    {
        // the slope of two bells added up, one at 0 and one at 1 that is twice as high. It is 0 at the maximum
        // at both ends it is below 1e-16, which is less than the rounding at the maximum
        // the expected value is from Python's mpmath, worked out to 30 digits
        static double Bell(double x) => Math.Exp(-x * x / 2);

        var maximum = Root.Between(x => -(x * Bell(x) + 2 * (x - 1) * Bell(x - 1)), -10, 10);

        Assert.Equal(0.712007673758504364, maximum, 1e-15);
    }

    [Fact]
    public void Between_WhenBothEndsHaveTheSameSign_ThrowsArgumentException()
    {
        // x^2 - 1 has two roots between -2 and 3, and is above 0 at both ends
        var error = Assert.Throws<ArgumentException>("f", () => Root.Between(x => x * x - 1, -2, 3));

        Assert.Contains("f(-2) is 3 and f(3) is 8", error.Message);
    }

    [Fact]
    public void Between_WhenFunctionJumpsOverZero_SaysWhere()
    {
        // floor(x) - 0.5 goes from -0.5 to 0.5 at 1, and tan(x) from very large to very negative at pi / 2
        var step = Assert.Throws<CalculationException>(() => Root.Between(x => Math.Floor(x) - 0.5, 0, 1.7));
        Assert.Contains("jumps over 0 near 1,", step.Message);

        var tan = Assert.Throws<CalculationException>(() => Root.Between(Math.Tan, 1, 2));
        Assert.Contains("jumps over 0 near 1.570796", tan.Message);

        // from -1 to 1 at x = 1, where the line itself goes up to 100
        Assert.Throws<CalculationException>(() => Root.Between(x => 100 * (x - 1) + (x < 1 ? -1 : 1), 0, 2));
    }

    [Fact]
    public void Between_WhenFunctionIsInfiniteOnOneSideOnly_ThrowsCalculationException()
    {
        // below 0.3 this is always -1, and just above it 1 / (x - 0.3) is enormous, so it never comes near 0
        var error = Assert.Throws<CalculationException>(
            () => Root.Between(x => x <= 0.3 ? -1 : 1 / (x - 0.3), 0, 1));

        Assert.Contains("jumps over 0 near 0.3", error.Message);
    }

    [Fact]
    public void Between_WhenAnEndIsNotFinite_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("from", () => Root.Between(x => x, double.NegativeInfinity, 1));
        Assert.Throws<ArgumentOutOfRangeException>("to", () => Root.Between(x => x, -1, double.NaN));
    }
}
