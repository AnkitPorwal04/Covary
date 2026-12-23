using Covary.Numerics.Calculus;
using Covary.Numerics.Interpolation;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Interpolation;

public class CubicSplineTests
{
    // uneven gaps, so that a mistake in the widths shows
    private static readonly double[] X = [0, 1, 1.5, 3, 3.2, 5];
    private static readonly double[] Y = [2, -1, 0, 4, 3, 3.5];

    [Fact]
    public void Through_WhenPointsMakeAPeak_MatchesHandWorkedCurve()
    {
        // all gaps are 1, so the equations are 3a = 3, a + 4b + c = -12 and 3c = 3 for the second derivatives a,
        // b and c at the inner points. That gives a = 1, b = -3.5 and c = 1
        // halfway from 1 to 2 the line is at 0.5, and 0.5^3 - 0.5 = -0.375 bends it by -0.375 * (1 - 3.5) / 6 = 5/32
        var spline = CubicSpline.Through([0, 1, 2, 3, 4], [0, 0, 1, 0, 0]);

        Assert.Equal(21.0 / 32, spline.At(1.5), 1e-15);
        Assert.Equal(21.0 / 32, spline.At(2.5), 1e-15);

        // the line has slope 1, and at its left end the bend takes away (2 * 1 - 3.5) / 6 = -1/4
        Assert.Equal(1.25, spline.DerivativeAt(1), 1e-15);
        Assert.Equal(0, spline.DerivativeAt(2), 1e-15);
    }

    [Fact]
    public void At_WhenXIsAPoint_ReturnsItsHeight()
    {
        var spline = CubicSpline.Through(X, Y);

        Assert.Equal(Y, X.Select(spline.At));
    }

    [Fact]
    public void Through_WhenPointsLieOnACubic_FindsThatCubic()
    {
        static double Cubic(double x) => 2 - 3 * x - x * x + x * x * x;
        static double Slope(double x) => -3 - 2 * x + 3 * x * x;

        var fourPoints = CubicSpline.Through(X[..4], X[..4].Select(Cubic).ToArray());
        var sixPoints = CubicSpline.Through(X, X.Select(Cubic).ToArray());

        foreach (var x in new[] { 0, 0.3, 1, 1.2, 2, 2.9, 3 })
        {
            Assert.Equal(Cubic(x), fourPoints.At(x), 1e-13);
            Assert.Equal(Slope(x), fourPoints.DerivativeAt(x), 1e-13);
            Assert.Equal(Cubic(x), sixPoints.At(x), 1e-13);
            Assert.Equal(Slope(x), sixPoints.DerivativeAt(x), 1e-13);
        }
    }

    [Fact]
    public void Through_WhenGapsDifferByAMillion_StillFindsTheCubic()
    {
        static double Cubic(double x) => 2 - 3 * x - x * x + x * x * x;

        // the heights are rounded by about 1e-16, and dividing by a gap of 1e-6 makes that an error of 1e-10 in the
        // slope across it. The narrow gap is first, in the middle and last
        foreach (var x in new double[][] { [0, 1e-6, 1, 2, 3], [0, 1, 1 + 1e-6, 2, 3], [0, 1, 2, 3 - 1e-6, 3] })
        {
            var spline = CubicSpline.Through(x, x.Select(Cubic).ToArray());

            Assert.All([0.5, 1.5, 2.5], at => Assert.Equal(Cubic(at), spline.At(at), 1e-9));
        }
    }

    [Fact]
    public void Through_WhenThereAreTwoOrThreePoints_FindsTheLineOrParabola()
    {
        var line = CubicSpline.Through([1, 3], [2, 8]);
        Assert.Equal(3.5, line.At(1.5), 1e-15);
        Assert.Equal(3, line.DerivativeAt(3), 1e-15);

        // x^2 at 0, 1 and 4
        var parabola = CubicSpline.Through([0, 1, 4], [0, 1, 16]);
        Assert.Equal(0.25, parabola.At(0.5), 1e-15);
        Assert.Equal(9, parabola.At(3), 1e-14);
        Assert.Equal(8, parabola.DerivativeAt(4), 1e-14);
    }

    [Fact]
    public void Through_WhenGapsAreHalved_MakesTheErrorSixteenTimesSmaller()
    {
        // the largest error, and the ends count too
        double Error(int gaps)
        {
            var x = Enumerable.Range(0, gaps + 1).Select(i => 3.0 * i / gaps).ToArray();
            var spline = CubicSpline.Through(x, x.Select(Math.Exp).ToArray());

            return Enumerable.Range(0, 1001).Select(i => 0.003 * i).Max(at => Math.Abs(spline.At(at) - Math.Exp(at)));
        }

        Assert.Equal(16, Error(40) / Error(80), 1.0);
    }

    [Fact]
    public void At_WhenCrossingAPoint_KeepsSlopeAndSecondDerivative()
    {
        var spline = CubicSpline.Through(X, Y);

        // each piece is a cubic, so its slope is a parabola q, and three values of q give its value and slope at p:
        // q(p) = 3 * q(p + h) - 3 * q(p + 2h) + q(p + 3h)
        // q'(p) = (-5 * q(p + h) + 8 * q(p + 2h) - 3 * q(p + 3h)) / (2h)
        // with h = 0.05 or -0.05, all three are on one side of p and inside the gap next to it
        (double Slope, double SecondDerivative) Beside(double p, double h)
        {
            var near = spline.DerivativeAt(p + h);
            var middle = spline.DerivativeAt(p + 2 * h);
            var far = spline.DerivativeAt(p + 3 * h);

            return (3 * near - 3 * middle + far, (-5 * near + 8 * middle - 3 * far) / (2 * h));
        }

        Assert.All(X[1..^1], point =>
        {
            var before = Beside(point, -0.05);
            var after = Beside(point, 0.05);

            Assert.Equal(before.Slope, after.Slope, 1e-12);
            Assert.Equal(before.SecondDerivative, after.SecondDerivative, 1e-10);
        });
    }

    [Fact]
    public void DerivativeAt_WhenEstimatedFromValues_Agrees()
    {
        var spline = CubicSpline.Through(X, Y);

        // each x is at least 0.1 from the nearest point, so within 0.05 of it the curve is a single cubic
        Assert.All([0.5, 1.2, 2.5, 3.1, 4], x =>
            Assert.Equal(Derivative.At(spline.At, x, largestStep: 0.05), spline.DerivativeAt(x), 1e-11));
    }

    [Fact]
    public void Through_WhenEveryConditionIsWrittenOut_MatchesADenseSolve()
    {
        // give each gap its own a + b * t + c * t^2 + d * t^3, where t is the distance from its left point
        // then write every condition as a row, and let Lu find all the coefficients at once
        var gaps = X.Length - 1;
        var rows = new List<double[]>();
        var totals = new List<double>();

        void Require(double total, params (int Gap, double[] Terms)[] parts)
        {
            var row = new double[4 * gaps];
            foreach (var (gap, terms) in parts) terms.CopyTo(row, 4 * gap);
            rows.Add(row);
            totals.Add(total);
        }

        for (var i = 0; i < gaps; i++)
        {
            var t = X[i + 1] - X[i];
            Require(Y[i], (i, [1, 0, 0, 0]));
            Require(Y[i + 1], (i, [1, t, t * t, t * t * t]));
            if (i == gaps - 1) break;

            // the same slope and the same second derivative where the next piece starts
            Require(0, (i, [0, 1, 2 * t, 3 * t * t]), (i + 1, [0, -1, 0, 0]));
            Require(0, (i, [0, 0, 2, 6 * t]), (i + 1, [0, 0, -2, 0]));
        }

        // the first two pieces are the same cubic, and so are the last two
        Require(0, (0, [0, 0, 0, 1]), (1, [0, 0, 0, -1]));
        Require(0, (gaps - 2, [0, 0, 0, 1]), (gaps - 1, [0, 0, 0, -1]));

        var conditions = Matrix<double>.From(rows.ToArray());
        var all = Lu<double>.Factorize(conditions).Solve(Vector<double>.From(totals.ToArray()));
        var spline = CubicSpline.Through(X, Y);

        for (var i = 0; i < gaps; i++)
        {
            var t = 0.3 * (X[i + 1] - X[i]);
            var expected = all[4 * i] + t * (all[4 * i + 1] + t * (all[4 * i + 2] + t * all[4 * i + 3]));

            Assert.Equal(expected, spline.At(X[i] + t), 1e-12);
        }
    }

    [Fact]
    public void Natural_WhenPointsMakeAPeak_MatchesHandWorkedCurve()
    {
        // m is 0 at both ends, so the one equation is 4 * m = 6 * (-1 - 1), and m = -3 at the peak
        // halfway along the first gap the line is at 0.5, and the bend adds (0.5^3 - 0.5) * -3 / 6 = 3/16
        var spline = CubicSpline.Natural([0, 1, 2], [0, 1, 0]);

        Assert.Equal(11.0 / 16, spline.At(0.5), 1e-15);
        Assert.Equal(11.0 / 16, spline.At(1.5), 1e-15);
        Assert.Equal(0, spline.DerivativeAt(1), 1e-15);
    }

    [Fact]
    public void Clamped_WhenBothEndsAreLevel_MatchesHandWorkedCurve()
    {
        // 3x^2 - 2x^3 goes from 0 to 1, and its slope 6x - 6x^2 is 0 at both. At 1/4 it is 3/16 - 2/64 = 5/32
        var step = CubicSpline.Clamped([0, 1], [0, 1], firstSlope: 0, lastSlope: 0);

        Assert.Equal(5.0 / 32, step.At(0.25), 1e-15);
        Assert.Equal(1.5, step.DerivativeAt(0.5), 1e-15);
        Assert.Equal(0, step.DerivativeAt(1), 1e-15);
    }

    [Fact]
    public void Clamped_WhenPointsLieOnACubic_FindsThatCubic()
    {
        static double Cubic(double x) => 2 - 3 * x - x * x + x * x * x;
        static double Slope(double x) => -3 - 2 * x + 3 * x * x;

        var spline = CubicSpline.Clamped(X, X.Select(Cubic).ToArray(), Slope(0), Slope(5));

        Assert.All([0, 0.3, 1.2, 3.1, 4.9, 5], x => Assert.Equal(Cubic(x), spline.At(x), 1e-12));
    }

    [Fact]
    public void NaturalAndClamped_WhenGapsAreUneven_AgreeWithSciPy()
    {
        // scipy.interpolate.CubicSpline with bc_type="natural", and with bc_type=((1, 1), (1, -2))
        var natural = CubicSpline.Natural(X, Y);
        Assert.Equal(-0.06078081311871841, natural.At(0.5), 1e-14);
        Assert.Equal(4.310033698022059, natural.At(2.5), 1e-14);
        Assert.Equal(2.1492086749083157, natural.At(4.5), 1e-14);
        Assert.Equal(6.851981060547751, natural.Integral(0.5, 4.5), 1e-13);

        var clamped = CubicSpline.Clamped(X, Y, firstSlope: 1, lastSlope: -2);
        Assert.Equal(0.7579746136865342, clamped.At(0.5), 1e-14);
        Assert.Equal(4.393058621535442, clamped.At(2.5), 1e-14);
        Assert.Equal(3.460315546107796, clamped.At(4.5), 1e-14);
        Assert.Equal(8.127294099578483, clamped.Integral(0.5, 4.5), 1e-13);
    }

    [Fact]
    public void NaturalAndClamped_WhenArgumentsAreNotUsable_NameTheProblem()
    {
        Assert.Throws<ArgumentException>("x", () => CubicSpline.Natural([0, 2, 2], [1, 2, 3]));
        Assert.Throws<ArgumentException>("x", () => CubicSpline.Clamped([0, 2, 2], [1, 2, 3], 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>("firstSlope", () => CubicSpline.Clamped(X, Y, double.NaN, 0));
        Assert.Throws<ArgumentOutOfRangeException>("lastSlope", () => CubicSpline.Clamped(X, Y, 0, double.NaN));
    }

    [Fact]
    public void Integral_WhenPointsMakeAPeak_MatchesHandWorking()
    {
        // the bend adds -width^3 * (m_i + m_(i+1)) / 24 to the area below each line. The first test has m = 1, -3.5, 1
        // at the inner points, and not-a-knot makes both ends 1 + (1 + 3.5) = 5.5
        // the lines have an area of 1, so the total is 1 - (6.5 - 2.5 - 2.5 + 6.5) / 24 = 2/3
        var spline = CubicSpline.Through([0, 1, 2, 3, 4], [0, 0, 1, 0, 0]);

        Assert.Equal(2.0 / 3, spline.Integral(0, 4), 1e-15);
        Assert.Equal(-1.0 / 3, spline.Integral(4, 2), 1e-15);
    }

    [Fact]
    public void Through_WhenPointsChangeLater_KeepsTheCurve()
    {
        double[] x = [0, 1];
        double[] y = [0, 1];
        var spline = CubicSpline.Through(x, y);

        x[1] = 5;
        y[1] = 5;

        Assert.Equal(1, spline.At(1));
    }

    [Theory]
    [InlineData(-0.001)]
    [InlineData(5.001)]
    [InlineData(double.NaN)]
    public void At_WhenXIsOutsideThePoints_ThrowsArgumentOutOfRangeException(double x)
    {
        var spline = CubicSpline.Through(X, Y);

        var error = Assert.Throws<ArgumentOutOfRangeException>("x", () => spline.At(x));
        Assert.Contains("from 0 to 5", error.Message);
        Assert.Throws<ArgumentOutOfRangeException>("x", () => spline.DerivativeAt(x));
    }

    [Fact]
    public void Through_WhenPointsAreNotUsable_NamesTheProblem()
    {
        Assert.Throws<ArgumentException>("x", () => CubicSpline.Through([1], [1]));
        Assert.Throws<ArgumentException>("y", () => CubicSpline.Through([1, 2], [1]));

        var repeated = Assert.Throws<ArgumentException>("x", () => CubicSpline.Through([0, 2, 2], [1, 2, 3]));
        Assert.Contains("x[2] is 2, but must be more than 2", repeated.Message);

        var missing = Assert.Throws<ArgumentException>("y", () => CubicSpline.Through([0, 1], [1, double.NaN]));
        Assert.Contains("y[1]", missing.Message);
        Assert.Throws<ArgumentException>("x", () => CubicSpline.Through([0, double.PositiveInfinity], [1, 2]));
    }
}
