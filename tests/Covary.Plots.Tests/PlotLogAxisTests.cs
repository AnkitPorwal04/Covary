using Covary.Plots.Marks;
using static Covary.Plots.Tests.PlotHelpers;

namespace Covary.Plots.Tests;

public class PlotLogAxisTests
{
    [Fact]
    public void LogXAndLogY_WhenSet_GiveEachPowerOfTenTheSameLength()
    {
        var plot = new Plot { LogX = true, LogY = true, XLimits = (1, 1000), YLimits = (0.01, 100) };
        plot.Scatter([10], [1]);

        var figure = new SvgFigure(plot.ToSvg());

        // 10 is one of three powers of ten across, and 1 is two of four up
        var (left, top, right, bottom) = figure.Frame;
        var dot = Assert.Single(figure.Shapes("circle"));
        Assert.Equal(left + (right - left) / 3, (double)dot.Attribute("cx")!, tolerance: 0.01);
        Assert.Equal((top + bottom) / 2, (double)dot.Attribute("cy")!, tolerance: 0.01);
    }

    [Fact]
    public void Function_WhenAPowerLawOnTwoLogAxes_IsAStraightLineWithThePowerAsItsSlope()
    {
        var plot = new Plot { LogX = true, LogY = true, EqualScales = true };
        plot.Function(x => 7 * Math.Pow(x, -1.5), 1e-3, 1e3);

        var points = Assert.Single(new SvgFigure(plot.ToSvg(2000, 2000)).Lines).Chunk(2).ToArray();

        // y counts down the page, so a slope of -1.5 goes down 1.5 pixels for each one across
        var start = points[0];
        Assert.All(points[1..], p => Assert.Equal(1.5 * (p[0] - start[0]), p[1] - start[1], tolerance: 0.03));
    }

    [Fact]
    public void Function_WhenXIsLogarithmic_SpacesItsSamplesEvenlyInTheLogarithm()
    {
        var plot = new Plot { LogX = true };
        plot.Function(Math.Log10, 0.01, 100, samples: 5);

        var x = Assert.Single(plot.Series).X;

        Assert.Equal([-2, -1, 0, 1, 2], x.Select(value => Math.Round(Math.Log10(value), 12)));
        Assert.Equal((0.01, 100), (x[0], x[^1]));
    }

    [Fact]
    public void ToSvg_WhenAxesAreLogarithmic_DrawsWhatTheLogarithmsWouldOnLinearAxes()
    {
        var random = new Random(4);
        double[] x = [.. Enumerable.Range(0, 30).Select(i => 0.2 * i - 100 + random.NextDouble() / 10)];
        double[] lower = [.. x.Select(_ => 8 * random.NextDouble() - 4)];
        double[] upper = [.. lower.Select(low => low + random.NextDouble())];

        var log = new Plot { LogX = true, LogY = true, XLimits = (1e-101, 1e-93), YLimits = (1e-5, 1e6) };
        log.FillBetween(Powers(x), Powers(lower), Powers(upper));
        log.Line(Powers(x), Powers(lower));
        var linear = new Plot { XLimits = (-101, -93), YLimits = (-5, 6) };
        linear.FillBetween(x, lower, upper);
        linear.Line(x, lower);

        var (actual, expected) = (new SvgFigure(log.ToSvg()), new SvgFigure(linear.ToSvg()));

        // the labels up the side have other widths, so compare how far along the frame each point is
        AssertSamePlaces(expected.Frame, expected.Lines[0], actual.Frame, actual.Lines[0]);
        AssertSamePlaces(expected.Frame, expected.Bands[0], actual.Frame, actual.Bands[0]);
    }

    [Fact]
    public void HeatMapAndContours_WhenAxesAreLogarithmic_AreSampledEvenlyInTheLogarithm()
    {
        var log = new Plot { LogX = true, LogY = true };
        log.HeatMap((x, y) => Math.Log10(x) * Math.Log10(y), (0.1, 100), (1e-3, 10));
        log.Contours((x, y) => Math.Log10(x) * Math.Log10(y), (0.1, 100), (1e-3, 10));
        var linear = new Plot();
        linear.HeatMap((x, y) => x * y, (-1, 2), (-3, 1));
        linear.Contours((x, y) => x * y, (-1, 2), (-3, 1));

        var actual = log.Marks.OfType<HeatMap>().Single().Grid;
        var expected = linear.Marks.OfType<HeatMap>().Single().Grid;

        Assert.All(
            expected.Heights.Cast<double>().Zip(actual.Heights.Cast<double>()),
            pair => Assert.Equal(pair.First, pair.Second, tolerance: 1e-12));
        Assert.Equal((100, 10), (actual.Corner(100, 100).X, actual.Corner(100, 100).Y));
        Assert.Equal(
            linear.Marks.OfType<Contours>().Single().Lines.Select(line => line.Level.Label),
            log.Marks.OfType<Contours>().Single().Lines.Select(line => line.Level.Label));
    }

    [Fact]
    public void HeatMap_WhenOnlyXIsLogarithmic_SamplesYEvenly()
    {
        var plot = new Plot { LogX = true };
        plot.HeatMap((x, y) => x * y, (1, 100), (1, 3));

        // half way along, x is root(1 * 100) = 10 and y is (1 + 3) / 2 = 2
        var corner = plot.Marks.OfType<HeatMap>().Single().Grid.Corner(50, 50);
        Assert.Equal(10, corner.X, precision: 12);
        Assert.Equal(2, corner.Y, precision: 12);
        Assert.Equal(20, corner.Height, precision: 12);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-2)]
    [InlineData(double.PositiveInfinity)]
    public void LogAxes_WhenAValueHasNoPlaceOnThem_ThrowNamingThePosition(double bad)
    {
        var plot = new Plot { LogX = true, LogY = true };

        AssertRejects($"x[1] is {bad}, but must be above 0", () => plot.Line([1, bad], [1, 1]));
        AssertRejects($"y[1] is {bad}, but must be above 0", () => plot.Line([1, 2], [1, bad]));
        AssertRejects($"y[0] is {bad}", () => plot.Scatter([1], [bad]));
        AssertRejects($"lower[0] is {bad}", () => plot.FillBetween([1], [bad], [1]));
        AssertRejects($"x is {bad}", () => plot.LineAtX(bad));
        AssertRejects($"y is {bad}", () => plot.LineAtY(bad));
        AssertRejects($"from is {bad}", () => plot.Function(x => x, bad, 1));
        AssertRejects("f(1) is", () => plot.Function(_ => bad, 1, 2));
        AssertRejects($"The shape has a point at (1, {bad})", () => plot.Segment((1, 1), (1, bad)));
        AssertRejects($"The shape has a point at ({bad}, 1)", () => plot.Text((bad, 1), "a"));
        AssertRejects($"Min is {bad}", () => plot.HeatMap((x, y) => x, (bad, 1), (1, 2)));
        AssertRejects($"Min is {bad}", () => plot.XLimits = (bad, 1));
        Assert.Empty(plot.Marks);
    }

    [Fact]
    public void LogAxes_WhenLimitsAreGivenFirst_StillCheckThem()
    {
        Assert.Throws<ArgumentException>("XLimits", () => new Plot { XLimits = (0, 1), LogX = true });
        Assert.Throws<ArgumentException>("YLimits", () => new Plot { YLimits = (-1, 1), LogY = true });
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void LogAxes_WhenAMarkNeedsEqualSteps_RejectIt(bool logX, bool logY)
    {
        var plot = new Plot { LogX = logX, LogY = logY };

        Assert.Throws<InvalidOperationException>(() => plot.Bars([1, 2], [1, 2]));
        Assert.Throws<InvalidOperationException>(() => plot.Bars(["a", "b"], [1, 2]));
        Assert.Throws<InvalidOperationException>(() => plot.Histogram([1, 2, 3]));
        Assert.Throws<InvalidOperationException>(() => plot.Circle((2, 2), 1));
        Assert.Throws<InvalidOperationException>(() => plot.VectorField((x, y) => (1, 1), (1, 2), (1, 2)));
        Assert.Throws<InvalidOperationException>(() => plot.SlopeField((x, y) => 1, (1, 2), (1, 2)));
        Assert.Empty(plot.Marks);
    }

    [Fact]
    public void FillUnder_WhenOnlyXIsLogarithmic_StillReachesDownToZero()
    {
        var plot = new Plot { LogX = true };
        plot.FillUnder(x => 1, 1, 100);

        Assert.Equal((1, 0), Assert.IsType<Polygon>(Assert.Single(plot.Marks)).Points[0]);
        Assert.Throws<InvalidOperationException>(() => new Plot { LogY = true }.FillUnder(x => 1, 1, 100));
    }

    [Fact]
    public void LogAxes_WhenAPointIsNaN_LeaveAGap()
    {
        var plot = new Plot { LogY = true };
        plot.Line([0, 1, 2, 3, 4], [1, 2, double.NaN, 4, 5]);

        Assert.Equal([4, 4], new SvgFigure(plot.ToSvg()).Lines.Select(line => line.Length));
    }

    [Fact]
    public void LineAtXAndLineAtY_WhenAxesAreLogarithmic_CrossTheWholePlot()
    {
        var plot = new Plot { LogX = true, LogY = true };
        plot.Scatter([1, 100], [1, 100]);
        plot.LineAtX(10);
        plot.LineAtY(10);

        var figure = new SvgFigure(plot.ToSvg());

        var (left, top, right, bottom) = figure.Frame;
        Assert.Equal((left + right) / 2, figure.Lines[0][0], tolerance: 0.01);
        Assert.True(figure.Lines[0][1] > bottom && figure.Lines[0][3] < top);
        Assert.Equal((top + bottom) / 2, figure.Lines[1][1], tolerance: 0.01);
        Assert.True(figure.Lines[1][0] < left && figure.Lines[1][2] > right);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5e-9)]
    [InlineData(1e100)]
    public void ToSvg_WhenThereIsOnePoint_PutsItInTheMiddleWhateverItsUnits(double value)
    {
        var plot = new Plot { LogX = true, LogY = true };
        plot.Scatter([value], [value]);

        var figure = new SvgFigure(plot.ToSvg());

        var (left, top, right, bottom) = figure.Frame;
        var dot = Assert.Single(figure.Shapes("circle"));
        Assert.Equal((left + right) / 2, (double)dot.Attribute("cx")!, tolerance: 0.01);
        Assert.Equal((top + bottom) / 2, (double)dot.Attribute("cy")!, tolerance: 0.01);
    }

    [Theory]
    [InlineData(800, new[] { "200000", "500000", "1000000", "2000000", "5000000" })]
    [InlineData(340, new[] { "200000", "1000000", "5000000" })] // one power of ten alone would not show the scale
    public void ToSvg_WhenLabelsDoNotAllFit_KeepsAtLeastTwo(int width, string[] expected)
    {
        var plot = new Plot { LogX = true };
        plot.Line([2e5, 5e6], [0, 1]);

        Assert.Equal(expected, XLabels(plot.ToSvg(width)));
    }

    [Fact]
    public void ToSvg_WhenEverySecondLabelIsLeftOut_KeepsThePowerOfTen()
    {
        var plot = new Plot { LogX = true };
        plot.Line([4e5, 6e6], [0, 1]);

        // there are ticks at 500000, 1000000, 2000000 and 5000000
        Assert.Equal(["1000000", "5000000"], XLabels(plot.ToSvg(width: 260)));
    }

    [Fact]
    public void ToSvg_WhenThereIsNoRoomForTwoAndFive_KeepsThePowersOfTen()
    {
        var plot = new Plot { LogX = true };
        plot.Line([0.001, 0.1], [0, 1]);

        Assert.Equal(["0.001", "0.01", "0.1"], XLabels(plot.ToSvg(width: 300)));
    }

    [Fact]
    public void ToSvg_WhenAHeatMapHasLogAxes_KeepsItsKeyLinear()
    {
        var plot = new Plot { LogX = true, LogY = true };
        plot.HeatMap((x, y) => Math.Log10(x), (1, 1e10), (1, 10));

        // the key runs from 0 at the bottom to 10 at the top, so its labels are evenly spaced
        var labels = new SvgFigure(plot.ToSvg()).TextPositions("start", "y");
        Assert.Equal([404, 332, 260, 188, 116, 44], labels);
    }

    private static double[] Powers(double[] logs) => [.. logs.Select(log => Math.Pow(10, log))];

    private static string[] XLabels(string svg) =>
    [
        .. new SvgFigure(svg).Shapes("text")
            .Where(text => (string?)text.Attribute("text-anchor") == "middle")
            .Select(text => text.Value)
    ];

    /// <summary>Compares points as fractions of their frames, to within the rounding to 0.01 pixels.</summary>
    private static void AssertSamePlaces(
        (double Left, double Top, double Right, double Bottom) expectedFrame,
        double[] expected,
        (double Left, double Top, double Right, double Bottom) actualFrame,
        double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(Fraction(expectedFrame, expected, i), Fraction(actualFrame, actual, i), tolerance: 5e-5);
        }

        static double Fraction((double Left, double Top, double Right, double Bottom) frame, double[] numbers, int i) =>
            i % 2 == 0
                ? (numbers[i] - frame.Left) / (frame.Right - frame.Left)
                : (numbers[i] - frame.Top) / (frame.Bottom - frame.Top);
    }
}
