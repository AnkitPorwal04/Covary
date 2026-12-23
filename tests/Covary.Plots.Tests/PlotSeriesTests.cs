namespace Covary.Plots.Tests;

public class PlotSeriesTests
{
    [Fact]
    public void Line_WhenGivenThreePoints_JoinsThemInOrder()
    {
        var plot = new Plot();
        plot.Line([0, 100, 50], [0, 100, 50]);

        var line = Assert.Single(new SvgFigure(plot.ToSvg(width: 191, height: 198)).Lines);

        // the label "100" is 3 * 0.6 * 12 = 21.6 wide, so the data starts at 26 + 21.6 + 8 = 55.6
        // that leaves 191 - 55.6 - 20 = 115.4 pixels across for the range -4 to 104, and 198 - 90 = 108 down
        // x = 0 is at 55.6 + 115.4 * 4/108 = 59.87, and y = 0 is 4 pixels up from the bottom at 148
        Assert.Equal([59.87, 144, 166.73, 44, 113.3, 94], line);
    }

    [Fact]
    public void Line_WhenYHasNaN_LeavesAGap()
    {
        var plot = new Plot();
        plot.Line([0, 1, 2, 3, 4], [1, 2, double.NaN, 4, 5]);

        var lines = new SvgFigure(plot.ToSvg()).Lines;

        // two points on each side of the gap, and two numbers for each point
        Assert.Equal([4, 4], lines.Select(line => line.Length));
    }

    [Fact]
    public void Line_WhenYIsNaN_DoesNotStretchTheAxisToThatPoint()
    {
        var gap = new Plot();
        gap.Line([0, 1, 100], [1, 2, double.NaN]);
        var expected = new Plot();
        expected.Line([0, 1], [1, 2]);

        Assert.Equal(expected.ToSvg(), gap.ToSvg());
    }

    [Fact]
    public void Line_WhenPointIsBetweenGaps_DrawsADot()
    {
        var plot = new Plot();
        plot.Line([0, 1, 2], [double.NaN, 5, double.NaN]);

        var dot = Assert.Single(new SvgFigure(plot.ToSvg()).Lines);

        Assert.Equal(dot[..2], dot[2..]);
    }

    [Theory]
    [InlineData(double.NaN, 0, "x[1]")]
    [InlineData(double.PositiveInfinity, 0, "x[1]")]
    [InlineData(0, double.NegativeInfinity, "y[1]")]
    [InlineData(0, 1e301, "y[1]")]
    public void Line_WhenValueCannotBeDrawn_ThrowsNamingThePosition(double x, double y, string position)
    {
        var plot = new Plot();

        var exception = Assert.Throws<ArgumentException>(() => plot.Line([0, x], [0, y]));

        Assert.StartsWith(position, exception.Message);
        Assert.Empty(plot.Series);
    }

    [Fact]
    public void Line_WhenNothingCanBeDrawn_ThrowsAndLeavesPlotUnchanged()
    {
        var plot = new Plot();

        Assert.Throws<ArgumentException>(() => plot.Line([], []));
        Assert.Throws<ArgumentException>(() => plot.Line([0, 1], [0]));
        Assert.Throws<ArgumentException>(() => plot.Line([0, 1], [0, 1, 2]));
        Assert.Throws<ArgumentException>(() => plot.Line([0, 1], [double.NaN, double.NaN]));

        Assert.Empty(plot.Series);
    }

    [Fact]
    public void LineAtX_WhenDrawn_CrossesTheWholePlotThroughThatX()
    {
        var plot = new Plot();
        plot.Scatter([0, 50, 100], [0, 1, 2]);
        plot.LineAtX(50, label: "Mean");

        var figure = new SvgFigure(plot.ToSvg());

        var line = figure.Lines[0];
        var middleDot = figure.Shapes("circle").ElementAt(1);
        Assert.Equal((double)middleDot.Attribute("cx")!, line[0]);
        Assert.Equal(line[0], line[2]);
        Assert.True(line[1] > figure.Frame.Bottom && line[3] < figure.Frame.Top);
        Assert.NotNull(figure.Text("Mean"));
    }

    [Fact]
    public void LineAtY_WhenItIsAboveThePoints_StretchesTheAxisToShowIt()
    {
        var plot = new Plot();
        plot.Scatter([0, 1], [0, 50]);
        plot.LineAtY(100);

        var figure = new SvgFigure(plot.ToSvg());

        var (left, top, right, bottom) = figure.Frame;
        var line = Assert.Single(figure.Lines);
        Assert.InRange(line[1], top, bottom);
        Assert.Equal(line[1], line[3]);
        Assert.True(line[0] < left && line[2] > right);

        // the x axis still fits the points, which are near its two ends
        var dots = figure.Shapes("circle").Select(dot => (double)dot.Attribute("cx")!).ToArray();
        Assert.True(dots[1] - dots[0] > 0.9 * (right - left));
    }

    [Fact]
    public void LineAtX_WhenItCannotBePlaced_Throws()
    {
        Assert.Throws<ArgumentException>("x", () => new Plot().LineAtX(double.NaN));
        Assert.Throws<ArgumentException>("y", () => new Plot().LineAtY(double.PositiveInfinity));

        // nothing says how high the plot is
        var plot = new Plot();
        plot.LineAtX(1);
        Assert.Throws<InvalidOperationException>(() => plot.ToSvg());
    }

    [Fact]
    public void Scatter_WhenYHasNaN_SkipsThatPoint()
    {
        var plot = new Plot();
        plot.Scatter([0, 1, 2], [1, double.NaN, 3]);

        Assert.Equal(2, new SvgFigure(plot.ToSvg()).Shapes("circle").Count());
    }

    [Fact]
    public void FillBetween_WhenGivenTwoCurves_TracesTheTopThenTheBottomBackwards()
    {
        var plot = new Plot { XLimits = (0, 100), YLimits = (0, 100) };
        plot.FillBetween([0, 100], [0, 0], [50, 100]);

        var figure = new SvgFigure(plot.ToSvg());

        // the limits put the corners of the band on the edges of the data, apart from the 50 at the top left
        var (left, top, right, bottom) = figure.Frame;
        var middle = (top + bottom) / 2;
        Assert.Equal([left, middle, right, top, right, bottom, left, bottom], Assert.Single(figure.Bands));
    }

    [Fact]
    public void FillBetween_WhenEitherCurveHasNaN_LeavesAGap()
    {
        var plot = new Plot();
        plot.FillBetween([0, 1, 2, 3, 4, 5], [0, 0, double.NaN, 0, 0, 0], [1, 1, 1, double.NaN, 1, 1]);

        // two points along the top and two along the bottom on each side, and two numbers for each point
        Assert.Equal([8, 8], new SvgFigure(plot.ToSvg()).Bands.Select(band => band.Length));
    }

    [Theory]
    [InlineData(0, 0, 1, "x[1]")] // the same x twice
    [InlineData(-1, 0, 1, "x[1]")]
    [InlineData(1, 2, 1, "lower[1]")]
    [InlineData(1, double.PositiveInfinity, 1, "lower[1]")]
    [InlineData(1, 0, double.PositiveInfinity, "upper[1]")]
    public void FillBetween_WhenValuesAreOutOfOrderOrInfinite_ThrowsNamingThePosition(
        double x,
        double lower,
        double upper,
        string position)
    {
        var plot = new Plot();

        var exception = Assert.Throws<ArgumentException>(() => plot.FillBetween([0, x], [0, lower], [1, upper]));

        Assert.StartsWith(position, exception.Message);
        Assert.Empty(plot.Series);
    }
}
