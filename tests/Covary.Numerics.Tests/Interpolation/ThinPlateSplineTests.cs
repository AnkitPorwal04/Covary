using Covary.Numerics.Interpolation;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Interpolation;

public class ThinPlateSplineTests
{
    private static readonly Matrix<double> Points = Matrix<double>.From(
        [[0, 1], [2, 0.5], [5, 0], [1, 3], [3.5, 2], [6, 3.5], [0.5, 5], [4, 4.5]]);

    private static readonly double[] Values = [2, -1, 0.5, 4, 3, -2, 1, 5];

    [Fact]
    public void Through_WhenOneCornerOfASquareIsRaised_AgreesWithTheEquationsSolvedByHand()
    {
        // the forces add up to 0, and so do their moments, so the corners (0, 0), (1, 0), (0, 1) and (1, 1) have the
        // weights w, -w, -w, w. As 1^2 * log(1) = 0, only the diagonals count: root(2)^2 * log(root(2)) = log(2)
        // the heights a + w log(2) = 0, a + b - w log(2) = 0 and a + 2b + w log(2) = 1 give w log(2) = 1/4, a = -1/4
        // and b = 1/2, with c = b. On the diagonal, at (t, t), r^2 is 2t^2, 2(1 - t)^2, and 1 - 2t + 2t^2 twice
        var plate = ThinPlateSpline.Through(Matrix<double>.From([[0, 0], [1, 0], [0, 1], [1, 1]]), [0, 0, 0, 1]);

        static double Hill(double squared) => squared * Math.Log(squared) / 2;
        var bend = Hill(2 * 0.09) + Hill(2 * 0.49) - 2 * Hill(1 - 0.6 + 0.18);
        Assert.Equal(bend / (4 * Math.Log(2)) - 0.25 + 0.3, plate.At(0.3, 0.3), 1e-15);

        // in the middle, all four are equally far away and cancel, which leaves the plane: -1/4 + 1/4 + 1/4
        Assert.Equal(0.25, plate.At(0.5, 0.5), 1e-15);
    }

    [Fact]
    public void Through_WhenPointsAreScattered_AgreesWithSciPy()
    {
        // scipy.interpolate.RBFInterpolator, whose thin_plate_spline is the default, and the same equations solved with
        // 60 digits in mpmath, which gave these
        var plate = ThinPlateSpline.Through(Points, Values);

        Assert.Equal(0.96513048983071161, plate.At(1, 1), 1e-14);
        Assert.Equal(4.5908213206689238, plate.At(3, 3), 1e-14);
        Assert.Equal(0.0751310174295916, plate.At(5.5, 1), 1e-14);
        Assert.Equal(0.60408338311381427, plate.At(0, 0), 1e-14);
        Assert.Equal(-0.81383143853166392, plate.At(6, 5), 1e-14);
    }

    [Fact]
    public void Through_WhenThereAreThreeInputs_AgreesWithSciPy()
    {
        var points = Matrix<double>.From([[0, 0, 0], [1, 0, 2], [0, 3, 1], [2, 2, 0], [3, 1, 3], [1, 2, 3]]);
        var plate = ThinPlateSpline.Through(points, [1, 3, -2, 0, 4, 2]);

        Assert.Equal(1.2034619124753752, plate.At(1, 1, 1), 1e-14);
        Assert.Equal(2.580723956622286, plate.At(2, 1.5, 2.5), 1e-14);
    }

    [Fact]
    public void Through_WhenPointsLieOnAPlane_FindsThePlane()
    {
        var plate = ThinPlateSpline.Through(
            Points, [.. Enumerable.Range(0, Points.Rows).Select(i => 2 - 3 * Points[i, 0] + 0.5 * Points[i, 1])]);

        Assert.Equal(2 - 3 * 1.7 + 0.5 * 2.6, plate.At(1.7, 2.6), 1e-13);
    }

    [Fact]
    public void Through_WhenThereAreHundredsOfPoints_GoesThroughAllAndIsCloseBetweenThem()
    {
        static double Hills(double x, double y) => Math.Sin(3 * x) * Math.Cos(2 * y);
        var random = new Random(1);
        var points = Matrix<double>.Create(300, 2, (_, _) => random.NextDouble());
        var values = Enumerable.Range(0, 300).Select(i => Hills(points[i, 0], points[i, 1])).ToArray();

        var plate = ThinPlateSpline.Through(points, values);

        for (var i = 0; i < points.Rows; i++) Assert.Equal(values[i], plate.At(points.Row(i)), 1e-12);
        for (var x = 0.1; x < 0.95; x += 0.1) Assert.Equal(Hills(x, 1 - x), plate.At(x, 1 - x), 1e-3);
    }

    [Theory]
    [InlineData(1e-100, 0)]
    [InlineData(1e100, 0)]
    [InlineData(1000, 4_500_000)] // kilometres as metres north of the equator
    public void Through_WhenUnitAndOrderChange_FindsTheSameSurface(double unit, double origin)
    {
        var last = Points.Rows - 1;
        var points = Matrix<double>.Create(Points.Rows, 2, (i, j) => origin + unit * Points[last - i, j]);

        var plate = ThinPlateSpline.Through(points, [.. Values.Reverse()]);

        Assert.Equal(
            ThinPlateSpline.Through(Points, Values).At(3, 3), plate.At(origin + unit * 3, origin + unit * 3), 1e-12);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-7)]
    public void Through_WhenTwoPointsAreEqual_NamesThem(double apart)
    {
        var points = Matrix<double>.From([[0, 0], [4, 0], [1, 3], [4, apart]]);

        var error = Assert.Throws<ArgumentException>(() => ThinPlateSpline.Through(points, [1, 2, 3, 4]));

        Assert.StartsWith("Points 1 and 3 are equal", error.Message);
    }

    [Theory]
    [InlineData(0.3, 0)]
    [InlineData(0.3, 1e-9)]
    [InlineData(1e8, 1)] // hours beside pascals
    public void Through_WhenPointsAreOnALine_Throws(double slope, double off)
    {
        // rounding moves 0.1 * i and 0.3 * i a little off their line
        var points = Matrix<double>.Create(5, 2, (i, j) => j == 0 ? 0.1 * i + off * (i % 2) : slope * i + 0.7);

        var error = Assert.Throws<ArgumentException>(() => ThinPlateSpline.Through(points, [1, 2, 0, 4, 3]));

        Assert.StartsWith("The points are all on one line", error.Message);
    }

    [Theory]
    [InlineData(-0.1, 2)]
    [InlineData(2, 5.1)]
    [InlineData(double.NaN, 2)]
    public void At_WhenPointIsOutsideTheBox_Throws(double x, double y)
    {
        var plate = ThinPlateSpline.Through(Points, Values);

        Assert.Throws<ArgumentOutOfRangeException>(() => plate.At(x, y));
    }

    [Fact]
    public void At_WhenNumberOfInputsIsWrong_Throws()
    {
        var plate = ThinPlateSpline.Through(Points, Values);

        Assert.Throws<ArgumentException>(() => plate.At(1));
        Assert.Throws<ArgumentException>(() => plate.At(1, 2, 3));
    }

    [Fact]
    public void Through_WhenPointsOrValuesAreInvalid_Throws()
    {
        var points = Matrix<double>.From([[0, 0], [1, 0], [0, 1]]);

        Assert.Throws<ArgumentException>(() => ThinPlateSpline.Through(points, [1, 2]));
        Assert.Throws<ArgumentException>(() => ThinPlateSpline.Through(points, [1, 2, double.NaN]));
        Assert.Throws<ArgumentException>(() => ThinPlateSpline.Through(points / 0, [1, 2, 3]));
        Assert.Throws<ArgumentException>(() => ThinPlateSpline.Through(new Matrix<double>(3, 0), [1, 2, 3]));

        // two points do not decide a plane
        Assert.Throws<ArgumentException>(
            () => ThinPlateSpline.Through(Matrix<double>.From([[0, 0], [1, 0]]), [1, 2]));
    }
}
