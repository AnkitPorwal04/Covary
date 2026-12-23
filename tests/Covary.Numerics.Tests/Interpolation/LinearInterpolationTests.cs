using Covary.Numerics.Interpolation;

namespace Covary.Numerics.Tests.Interpolation;

public class LinearInterpolationTests
{
    [Fact]
    public void At_WhenXIsBetweenTwoRowsOfATable_ReadsBetweenThem()
    {
        // the vapour pressure of water in kPa at 20, 25 and 30 degrees. At 22 it is 2/5 of the way from 2.339 to 3.169:
        // 2.339 + 0.4 * 0.830 = 2.671
        var pressure = LinearInterpolation.Through([20, 25, 30], [2.339, 3.169, 4.246]);

        Assert.Equal(2.671, pressure.At(22), 1e-15);
        Assert.Equal([2.339, 3.169, 4.246], new double[] { 20, 25, 30 }.Select(pressure.At));
    }

    [Fact]
    public void Integral_WhenPointsMakeATriangle_AddsUpItsAreas()
    {
        // up from 0 to 2 over 2, then down to 0 over 1: 2 * 2 / 2 + 1 * 2 / 2 = 3
        var triangle = LinearInterpolation.Through([0, 2, 3], [0, 2, 0]);

        Assert.Equal(3, triangle.Integral(0, 3), 1e-15);

        // from 1 to 2 the mean height is 1.5, and from 2 to 2.5 it is 1.5 too
        Assert.Equal(2.25, triangle.Integral(1, 2.5), 1e-15);
        Assert.Equal(-2.25, triangle.Integral(2.5, 1), 1e-15);
        Assert.Equal(0, triangle.Integral(1, 1));
    }

    [Fact]
    public void Integral_WhenOneOfManyReadingsIsASpike_CountsIt()
    {
        // a triangle of width 2 and height 5 has an area of 5. Integral.Between samples the curve, and misses it
        var x = Enumerable.Range(0, 1001).Select(i => (double)i).ToArray();
        var y = new double[1001];
        y[437] = 5;
        var readings = LinearInterpolation.Through(x, y);

        Assert.Equal(5, readings.Integral(0, 1000), 1e-14);
    }

    [Fact]
    public void At_WhenPointsAreCloseTogetherAndFarFromZero_KeepsTheDigits()
    {
        // seconds since 1970
        var readings = LinearInterpolation.Through([1.7e9, 1.7e9 + 1, 1.7e9 + 3], [20, 21, 25]);

        Assert.Equal(20.25, readings.At(1.7e9 + 0.25));
        Assert.Equal(23, readings.At(1.7e9 + 2));
        Assert.Equal(66.5, readings.Integral(1.7e9, 1.7e9 + 3), 1e-13);
    }

    [Theory]
    [InlineData(-0.001)]
    [InlineData(3.001)]
    [InlineData(double.NaN)]
    public void At_WhenXIsOutsideThePoints_ThrowsArgumentOutOfRangeException(double x)
    {
        var line = LinearInterpolation.Through([0, 3], [1, 2]);

        var error = Assert.Throws<ArgumentOutOfRangeException>("x", () => line.At(x));
        Assert.Contains("from 0 to 3", error.Message);
        Assert.Throws<ArgumentOutOfRangeException>("from", () => line.Integral(x, 1));
        Assert.Throws<ArgumentOutOfRangeException>("to", () => line.Integral(1, x));
    }

    [Fact]
    public void Through_WhenPointsAreNotUsable_NamesTheProblem()
    {
        Assert.Throws<ArgumentException>("x", () => LinearInterpolation.Through([1], [1]));
        Assert.Throws<ArgumentException>("y", () => LinearInterpolation.Through([1, 2], [1]));
        Assert.Throws<ArgumentException>("y", () => LinearInterpolation.Through([1, 2], [1, double.NaN]));

        var unsorted = Assert.Throws<ArgumentException>("x", () => LinearInterpolation.Through([0, 2, 1], [1, 2, 3]));
        Assert.Contains("x[2] is 1, but must be more than 2", unsorted.Message);
    }

    [Fact]
    public void Through_WhenPointsChangeLater_KeepsTheLines()
    {
        double[] x = [0, 1];
        double[] y = [0, 1];
        var line = LinearInterpolation.Through(x, y);

        x[1] = 5;
        y[1] = 5;

        Assert.Equal(1, line.At(1));
    }
}
