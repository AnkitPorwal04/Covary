using Covary.Numerics.Calculus;

namespace Covary.Numerics.Tests.Calculus;

/// <summary>Double integrals, as one integral inside another: the volume under a surface, slice by slice.</summary>
public class DoubleIntegralTests
{
    [Fact]
    public void Between_WhenNestedOverATriangle_MatchesHandWorkedVolume()
    {
        // the slice at x has the area x * (x^2 / 2), and x^4 / 8 has the derivative x^3 / 2
        var volume = Integral.Between(x => Integral.Between(y => x * y, 0, x), 0, 1);

        Assert.Equal(1.0 / 8, volume, 1e-14);
    }

    [Fact]
    public void Between_WhenNestedOverADisc_FindsTheVolumeOfADome()
    {
        // the edge of the disc is at y = -root(1 - x^2) and root(1 - x^2)
        // in rings of radius r, the dome 1 - r^2 has the volume of 2 * pi * r * (1 - r^2) from 0 to 1, which is pi / 2
        var volume = Integral.Between(x =>
        {
            var edge = Math.Sqrt(1 - x * x);
            return Integral.Between(y => 1 - x * x - y * y, -edge, edge);
        }, -1, 1);

        Assert.Equal(Math.PI / 2, volume, 1e-10);
    }

    [Fact]
    public void Between_WhenTheOrderOfNestingChanges_FindsTheSameVolume()
    {
        // the triangle 0 <= y <= x <= 1, cut along x and then along y
        static double F(double x, double y) => Math.Exp(-x * y) / (1 + x);

        var alongX = Integral.Between(x => Integral.Between(y => F(x, y), 0, x), 0, 1);
        var alongY = Integral.Between(y => Integral.Between(x => F(x, y), y, 1), 0, 1);

        Assert.Equal(alongX, alongY, 1e-10);
    }

    [Fact]
    public void Between_WhenARidgeCrossesTheSquareAtAnAngle_FindsTheVolume()
    {
        // |x - y| is two pyramids, each with a base of area 1/2, a height of 1 and so a volume of 1/6
        var volume = Integral.Between(x => Integral.Between(y => Math.Abs(x - y), 0, 1), 0, 1);

        Assert.Equal(1.0 / 3, volume, 1e-10);
    }

    [Fact]
    public void Between_WhenNestedOverAPlane_ThrowsButPolarCoordinatesWork()
    {
        // for x beyond 28, exp(-x^2 - y^2) is 0 at every y
        Assert.Throws<CalculationException>(() => Integral.Between(
            x => Integral.Between(
                y => Math.Exp(-x * x - y * y), double.NegativeInfinity, double.PositiveInfinity),
            double.NegativeInfinity, double.PositiveInfinity));

        // a ring of radius r has a length of 2 * pi * r. The volume is root(pi)^2 = pi
        var volume = Integral.Between(r => 2 * Math.PI * r * Math.Exp(-r * r), 0, double.PositiveInfinity);
        Assert.Equal(Math.PI, volume, 4e-10);
    }
}
