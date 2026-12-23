using Covary.Numerics.Calculus;
using Covary.Numerics.Interpolation;

namespace Covary.Numerics.Tests.Interpolation;

public class MonotoneSplineTests
{
    // uneven gaps, so that a mistake in the widths shows
    private static readonly double[] X = [0, 1, 1.5, 3, 3.2, 5];
    private static readonly double[] Y = [2, -1, 0, 4, 3, 3.5];

    [Fact]
    public void Through_WhenPointsRise_MatchesHandWorkedCurve()
    {
        // the lines have slopes 1 and 3, and equal weights give the middle point 2 / (1/1 + 1/3) = 1.5
        // the ends follow the parabola x^2, with slopes 0 and 4
        var curve = MonotoneSpline.Through([0, 1, 2], [0, 1, 4]);

        Assert.Equal(0, curve.DerivativeAt(0), 1e-15);
        Assert.Equal(1.5, curve.DerivativeAt(1), 1e-15);
        Assert.Equal(4, curve.DerivativeAt(2), 1e-15);

        // halfway, the four heights 0, 0, 1 - 1.5/3 = 0.5 and 1 have weights 1/8, 3/8, 3/8 and 1/8: 2.5/8 = 5/16
        Assert.Equal(5.0 / 16, curve.At(0.5), 1e-15);

        // and the area is their plain average: (0 + 0 + 0.5 + 1) / 4 = 3/8
        Assert.Equal(3.0 / 8, curve.Integral(0, 1), 1e-15);
        Assert.Equal(-3.0 / 8, curve.Integral(1, 0), 1e-15);
    }

    [Fact]
    public void At_WhenTheReadingsJump_StaysBetweenThemWhereACubicSplineDoesNot()
    {
        double[] hours = [0, 1, 2, 3, 4, 5];
        double[] rain = [0, 0, 0, 8, 8, 8];
        var monotone = MonotoneSpline.Through(hours, rain);
        var cubic = CubicSpline.Through(hours, rain);

        Assert.True(cubic.At(1.5) < -0.5);
        Assert.Equal(0, monotone.At(1.5));
        Assert.Equal(4, monotone.At(2.5), 1e-15);
        Assert.Equal(8, monotone.At(3.5));
    }

    [Fact]
    public void Through_WhenGapsAreUneven_AgreesWithSciPy()
    {
        // scipy.interpolate.PchipInterpolator
        var curve = MonotoneSpline.Through(X, Y);

        Assert.Equal(-0.29166666666666663, curve.At(0.5), 1e-14);
        Assert.Equal(-0.7551627906976744, curve.At(1.2), 1e-14);
        Assert.Equal(3.2110249784668383, curve.At(2.5), 1e-14);
        Assert.Equal(3.188357338820302, curve.At(4.5), 1e-14);
        Assert.Equal(2.811369509043928, curve.DerivativeAt(2.5), 1e-14);
        Assert.Equal(7.399628602816856, curve.Integral(0.5, 4.5), 1e-13);
    }

    [Fact]
    public void At_WhenPointsAreRandom_NeverTurnsBetweenTwoOfThem()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 200; trial++)
        {
            // whole heights from 0 to 9, so that many are equal or 0, and gaps from 0.001 to 1000
            var x = new double[8];
            for (var i = 1; i < x.Length; i++) x[i] = x[i - 1] + Math.Pow(10, 6 * random.NextDouble() - 3);
            var y = x.Select(_ => (double)random.Next(10)).ToArray();
            var curve = MonotoneSpline.Through(x, y);

            for (var i = 1; i < x.Length; i++)
            {
                var direction = Math.Sign(y[i] - y[i - 1]);
                var (lowest, highest) = (Math.Min(y[i - 1], y[i]), Math.Max(y[i - 1], y[i]));
                var heights = Enumerable.Range(0, 51)
                    .Select(step => curve.At(double.Lerp(x[i - 1], x[i], step / 50.0)))
                    .ToArray();

                Assert.All(heights, height => Assert.InRange(height, lowest, highest));
                Assert.All(heights.Zip(heights[1..]), pair =>
                    Assert.True(direction * (pair.Second - pair.First) >= -1e-14));
            }
        }
    }

    [Fact]
    public void DerivativeAt_WhenEstimatedFromValues_Agrees()
    {
        var curve = MonotoneSpline.Through(X, Y);

        // each x is at least 0.1 from the nearest point, so within 0.05 of it the curve is a single cubic
        Assert.All([0.5, 1.2, 2.5, 3.1, 4], x =>
            Assert.Equal(Derivative.At(curve.At, x, largestStep: 0.05), curve.DerivativeAt(x), 1e-11));
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void Through_WhenTheUnitsChange_GivesTheSameCurve(double unit)
    {
        var curve = MonotoneSpline.Through(X, Y);
        var tall = MonotoneSpline.Through(X, Y.Select(y => y * unit).ToArray());
        var wide = MonotoneSpline.Through(X.Select(x => x * unit).ToArray(), Y);

        Assert.Equal(curve.At(2.5), tall.At(2.5) / unit, 1e-14);
        Assert.Equal(curve.At(2.5), wide.At(2.5 * unit), 1e-14);
    }

    [Fact]
    public void Through_WhenThereAreTwoPoints_IsTheLine()
    {
        var line = MonotoneSpline.Through([1, 3], [2, 8]);

        Assert.Equal(3.5, line.At(1.5), 1e-15);
        Assert.Equal(3, line.DerivativeAt(3), 1e-15);
    }

    [Theory]
    [InlineData(-0.001)]
    [InlineData(5.001)]
    [InlineData(double.NaN)]
    public void At_WhenXIsOutsideThePoints_ThrowsArgumentOutOfRangeException(double x)
    {
        var curve = MonotoneSpline.Through(X, Y);

        Assert.Throws<ArgumentOutOfRangeException>("x", () => curve.At(x));
        Assert.Throws<ArgumentOutOfRangeException>("x", () => curve.DerivativeAt(x));
        Assert.Throws<ArgumentOutOfRangeException>("to", () => curve.Integral(1, x));
    }

    [Fact]
    public void Through_WhenPointsAreNotUsable_NamesTheProblem()
    {
        Assert.Throws<ArgumentException>("x", () => MonotoneSpline.Through([1], [1]));
        Assert.Throws<ArgumentException>("x", () => MonotoneSpline.Through([0, 2, 2], [1, 2, 3]));
        Assert.Throws<ArgumentException>("y", () => MonotoneSpline.Through([0, 1], [1, double.NaN]));
    }
}
