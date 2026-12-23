using Covary.Numerics.Interpolation;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Interpolation;

public class BilinearInterpolationTests
{
    [Fact]
    public void At_WhenBetweenFourEntriesOfATable_ReadsBetweenThem()
    {
        // the density of air in kg/m^3 at 1 and 2 bar, and at 0, 20 and 40 degrees
        var density = BilinearInterpolation.Through(
            [1, 2], [0, 20, 40], Matrix<double>.From([[1.275, 1.188, 1.112], [2.551, 2.377, 2.225]]));

        // at 5 degrees, a quarter of the way from 0 to 20: 1.275 - 0.087 / 4 = 1.25325 and 2.551 - 0.174 / 4 = 2.5075
        // at 1.4 bar it is 0.4 of the way from the first to the second: 1.25325 + 0.4 * 1.25425 = 1.75495
        Assert.Equal(1.75495, density.At(1.4, 5), 1e-15);
        Assert.Equal(2.377, density.At(2, 20));
        Assert.Equal(1.112, density.At(1, 40));
    }

    [Fact]
    public void Through_WhenHeightsAreAProduct_FindsItAndItsVolume()
    {
        // x * y is a straight line along x, and along y, but a curve along the diagonal
        double[] x = [0, 1, 4];
        double[] y = [-1, 2];
        var surface = BilinearInterpolation.Through(x, y, Matrix<double>.Create(3, 2, (i, j) => x[i] * y[j]));

        Assert.Equal(1.5 * 1.5, surface.At(1.5, 1.5), 1e-15);

        // the integral of x from 1 to 3 is 4, and that of y from 0 to 2 is 2
        Assert.Equal(8, surface.Integral((1, 3), (0, 2)), 1e-14);
        Assert.Equal(-8, surface.Integral((3, 1), (0, 2)), 1e-14);
        Assert.Equal(8, surface.Integral((3, 1), (2, 0)), 1e-14);
    }

    [Fact]
    public void At_WhenGridIsUneven_AgreesWithSciPy()
    {
        // scipy.interpolate.RegularGridInterpolator
        var surface = BilinearInterpolation.Through(BicubicSplineTests.X, BicubicSplineTests.Y, BicubicSplineTests.Z);
        var swapped = BilinearInterpolation.Through(
            BicubicSplineTests.Y, BicubicSplineTests.X, BicubicSplineTests.Z.Transpose());

        Assert.All([(0.5, -1, 0.5), (2.5, 1.5, 1.0 / 3), (4.5, 2.5, 3.361111111111111), (3.1, 0.25, 0.75)], point =>
        {
            var (x, y, expected) = point;
            Assert.Equal(expected, surface.At(x, y), 1e-14);
            Assert.Equal(expected, swapped.At(y, x), 1e-14);
        });
    }

    [Theory]
    [InlineData(-0.001, 1, "x")]
    [InlineData(2.001, 1, "x")]
    [InlineData(double.NaN, 1, "x")]
    [InlineData(1, -0.001, "y")]
    [InlineData(1, 3.001, "y")]
    [InlineData(1, double.NaN, "y")]
    public void At_WhenOutsideTheGrid_ThrowsArgumentOutOfRangeException(double x, double y, string name)
    {
        var surface = BilinearInterpolation.Through([0, 2], [0, 3], Matrix<double>.From([[1, 2], [3, 4]]));

        var error = Assert.Throws<ArgumentOutOfRangeException>(name, () => surface.At(x, y));
        Assert.Contains(name == "x" ? "x must be from 0 to 2" : "y must be from 0 to 3", error.Message);
        Assert.Throws<ArgumentOutOfRangeException>(name, () => surface.Integral((x, 1), (y, 1)));
        Assert.Throws<ArgumentOutOfRangeException>(name, () => surface.Integral((1, x), (1, y)));
    }

    [Fact]
    public void Through_WhenGridIsNotUsable_NamesTheProblem()
    {
        var values = new Matrix<double>(2, 3);

        Assert.Throws<ArgumentException>("x", () => BilinearInterpolation.Through([1, 1], [0, 1, 2], values));
        Assert.Throws<ArgumentException>("y", () => BilinearInterpolation.Through([0, 1], [0, 2, 1], values));
        Assert.Throws<ArgumentException>("values", () => BilinearInterpolation.Through([0, 1, 2], [0, 1], values));
    }
}
