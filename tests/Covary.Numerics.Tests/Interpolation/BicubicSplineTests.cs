using Covary.Numerics.Interpolation;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Interpolation;

public class BicubicSplineTests
{
    // uneven gaps, and more rows than columns, so that a mix-up of x and y shows
    internal static readonly double[] X = [0, 1, 1.5, 3, 3.2, 5];
    internal static readonly double[] Y = [-2, 0, 0.5, 2, 3];

    internal static readonly Matrix<double> Z = Matrix<double>.From(
    [
        [2, -1, 0, 4, 3], [1, 0, 2, 3, -2], [0, 5, 1, 1, 0], [3, 3, -4, 2, 1], [1, 2, 2, 0, 6], [-1, 0, 3, 5, 2]
    ]);

    private static BicubicSpline Through(double[] x, double[] y, Func<double, double, double> f) =>
        BicubicSpline.Through(x, y, Matrix<double>.Create(x.Length, y.Length, (i, j) => f(x[i], y[j])));

    [Fact]
    public void Through_WhenOnlyTheMiddleIsRaised_IsAProductOfTwoCurves()
    {
        // each value is p[i] * p[j], and then the surface is p(x) * p(y), where p is the curve that is worked out by
        // hand in CubicSplineTests: p(1.5) = 21/32, p(2) = 1, p'(1) = 5/4, p'(2) = 0, and its area is 2/3
        double[] places = [0, 1, 2, 3, 4];
        double[] p = [0, 0, 1, 0, 0];
        var hill = BicubicSpline.Through(places, places, Matrix<double>.Create(5, 5, (i, j) => p[i] * p[j]));

        Assert.Equal(21.0 / 32 * 21 / 32, hill.At(1.5, 2.5), 1e-15);

        var (alongX, alongY) = hill.GradientAt(1, 2);
        Assert.Equal(1.25, alongX, 1e-15);
        Assert.Equal(0, alongY, 1e-15);

        Assert.Equal(4.0 / 9, hill.Integral((0, 4), (0, 4)), 1e-15);
        Assert.Equal(-2.0 / 9, hill.Integral((0, 4), (4, 2)), 1e-15);
    }

    [Fact]
    public void At_WhenPointIsOnTheGrid_ReturnsItsValue()
    {
        var surface = BicubicSpline.Through(X, Y, Z);

        for (var i = 0; i < X.Length; i++)
        {
            Assert.Equal(Z.Row(i).ToArray(), Y.Select(y => surface.At(X[i], y)));
        }
    }

    [Theory]
    [InlineData(2, 2)]
    [InlineData(2, 5)]
    [InlineData(6, 2)]
    [InlineData(3, 4)]
    public void Through_WhenPointsLieOnAPlane_FindsThePlane(int rows, int columns)
    {
        var plane = Through(X[..rows], Y[..columns], (x, y) => 2 - 3 * x + 0.5 * y);

        Assert.Equal(2 - 3 * 0.7 + 0.5 * -0.4, plane.At(0.7, -0.4), 1e-14);
        Assert.Equal(-3, plane.GradientAt(0.7, -0.4).X, 1e-14);
        Assert.Equal(0.5, plane.GradientAt(0.7, -0.4).Y, 1e-14);
    }

    [Theory]
    [InlineData(4, 4)]
    [InlineData(6, 5)]
    public void Through_WhenPointsLieOnABicubic_FindsThatBicubic(int rows, int columns)
    {
        // f = (1 - 2x + x^3) * (y^3 - y^2) + x^2 * y
        static double F(double x, double y) => (1 - 2 * x + x * x * x) * (y * y * y - y * y) + x * x * y;
        static double AlongX(double x, double y) => (-2 + 3 * x * x) * (y * y * y - y * y) + 2 * x * y;
        static double AlongY(double x, double y) => (1 - 2 * x + x * x * x) * (3 * y * y - 2 * y) + x * x;

        var surface = Through(X[..rows], Y[..columns], F);

        foreach (var x in new[] { 0, 0.3, 1.2, 2.9, 3 })
        {
            foreach (var y in new[] { -2, -0.7, 0.4, 1.1, 2 })
            {
                Assert.Equal(F(x, y), surface.At(x, y), 1e-12);
                Assert.Equal(AlongX(x, y), surface.GradientAt(x, y).X, 1e-12);
                Assert.Equal(AlongY(x, y), surface.GradientAt(x, y).Y, 1e-12);
            }
        }

        // over x from 0 to 2 and y from 0 to 1: (2 - 4 + 4) * (1/4 - 1/3) + 8/3 * 1/2 = 7/6
        Assert.Equal(7.0 / 6, surface.Integral((0, 2), (0, 1)), 1e-13);
    }

    [Fact]
    public void Through_WhenGridIsUneven_AgreesWithSciPy()
    {
        // scipy.interpolate.RectBivariateSpline(x, y, z), with ev(x, y), ev(x, y, dx=1), ev(x, y, dy=1) and integral
        var surface = BicubicSpline.Through(X, Y, Z);

        Assert.Equal(-8.739906759906765, surface.At(0.5, -1), 1e-13);
        Assert.Equal(-4.521735478326385, surface.At(2.5, 1.5), 1e-13);
        Assert.Equal(-10.468680864589953, surface.At(4.5, 2.5), 1e-13);
        Assert.Equal(0.3377686722999223, surface.At(3.1, 0.25), 1e-13);

        Assert.Equal(11.80439393939393, surface.GradientAt(4.5, 2.5).X, 1e-12);
        Assert.Equal(31.45412375503284, surface.GradientAt(4.5, 2.5).Y, 1e-12);

        Assert.Equal(-37.35647682143878, surface.Integral((0, 5), (-2, 3)), 1e-12);
        Assert.Equal(14.07930534048847, surface.Integral((0.5, 4.5), (-1, 2.5)), 1e-12);
    }

    [Theory]
    [InlineData(2, 9)]
    [InlineData(3, 4)]
    [InlineData(40, 30)]
    public void At_WhenHeightsAreRandom_IsASplineOfSplines(int rows, int columns)
    {
        // 1e-9 beside 1e6, such as a thickness in metres and a pressure in pascals
        var random = new Random(1);
        var x = Enumerable.Range(0, rows).Select(i => 1e-9 * (i + 0.8 * random.NextDouble())).ToArray();
        var y = Enumerable.Range(0, columns).Select(j => 1e6 * (j + 0.8 * random.NextDouble())).ToArray();
        var values = Matrix<double>.Create(rows, columns, (_, _) => random.NextDouble());

        var surface = BicubicSpline.Through(x, y, values);
        var swapped = BicubicSpline.Through(y, x, values.Transpose());

        for (var k = 0; k < 50; k++)
        {
            var atX = double.Lerp(x[0], x[^1], random.NextDouble());
            var atY = double.Lerp(y[0], y[^1], random.NextDouble());

            // the simple way: read every row at atY, and solve the equations of a new spline through what they give
            var column = Enumerable.Range(0, rows).Select(i => CubicSpline.Through(y, values.Row(i)).At(atY)).ToArray();
            var expected = CubicSpline.Through(x, column).At(atX);

            Assert.Equal(expected, surface.At(atX, atY), 1e-12);
            Assert.Equal(expected, swapped.At(atY, atX), 1e-12);
        }
    }

    [Fact]
    public void Through_WhenGapsAreHalved_MakesTheErrorSixteenTimesSmaller()
    {
        static double Wave(double x, double y) => Math.Sin(x + 2 * y);

        // the largest error, and the edges count too. The steps of 0.03 give at least 5 in each gap
        double Error(int gaps)
        {
            var places = Enumerable.Range(0, gaps + 1).Select(i => 3.0 * i / gaps).ToArray();
            var surface = Through(places, places, Wave);
            var between = Enumerable.Range(0, 101).Select(i => 0.03 * i).ToArray();

            return between.Max(x => between.Max(y => Math.Abs(surface.At(x, y) - Wave(x, y))));
        }

        Assert.Equal(16, Error(10) / Error(20), 1.0);
    }

    [Fact]
    public void Through_WhenGridChangesLater_KeepsTheSurface()
    {
        double[] x = [0, 1];
        double[] y = [0, 1];
        var values = Matrix<double>.From([[0, 0], [0, 1]]);
        var surface = BicubicSpline.Through(x, y, values);

        x[1] = 5;
        y[1] = 5;
        values[1, 1] = 5;

        Assert.Equal(1, surface.At(1, 1));
    }

    [Theory]
    [InlineData(-0.001, 1, "x")]
    [InlineData(5.001, 1, "x")]
    [InlineData(double.NaN, 1, "x")]
    [InlineData(1, -2.001, "y")]
    [InlineData(1, 3.001, "y")]
    [InlineData(1, double.NaN, "y")]
    public void At_WhenOutsideTheGrid_ThrowsArgumentOutOfRangeException(double x, double y, string name)
    {
        var surface = BicubicSpline.Through(X, Y, Z);

        var error = Assert.Throws<ArgumentOutOfRangeException>(name, () => surface.At(x, y));
        Assert.Contains(name == "x" ? "x must be from 0 to 5" : "y must be from -2 to 3", error.Message);
        Assert.Throws<ArgumentOutOfRangeException>(name, () => surface.GradientAt(x, y));
        Assert.Throws<ArgumentOutOfRangeException>(name, () => surface.Integral((x, 1), (y, 1)));
        Assert.Throws<ArgumentOutOfRangeException>(name, () => surface.Integral((1, x), (1, y)));
    }

    [Fact]
    public void Through_WhenGridIsNotUsable_NamesTheProblem()
    {
        var swapped = Assert.Throws<ArgumentException>("values", () => BicubicSpline.Through(Y, X, Z));
        Assert.Contains("5 rows, one for each x, and 6 columns, one for each y, but got 6 by 5", swapped.Message);

        Assert.Throws<ArgumentException>("x", () => BicubicSpline.Through([1], [1, 2], new Matrix<double>(1, 2)));
        Assert.Throws<ArgumentException>("y", () => BicubicSpline.Through([1, 2], [1], new Matrix<double>(2, 1)));

        var unsorted = Assert.Throws<ArgumentException>(
            "y", () => BicubicSpline.Through([0, 1], [0, 2, 1], new Matrix<double>(2, 3)));
        Assert.Contains("y[2] is 1, but must be more than 2", unsorted.Message);

        var missing = Assert.Throws<ArgumentException>(
            "values", () => BicubicSpline.Through([0, 1], [0, 1], Matrix<double>.From([[1, 2], [double.NaN, 4]])));
        Assert.Contains("(1, 0)", missing.Message);
    }
}
