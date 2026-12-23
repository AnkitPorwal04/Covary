using static Covary.Plots.Tests.PlotHelpers;

namespace Covary.Plots.Tests;

public class PlotErrorBarTests
{
    [Fact]
    public void ErrorBars_WhenGivenMargins_DrawsABarWithTwoCapsThroughEachDot()
    {
        var plot = SquarePlot();
        plot.ErrorBars([2, 5], [3, 6], margins: [1, 2]);

        var figure = new SvgFigure(plot.ToSvg(100, 100));

        // each unit is 10 pixels, so the point (2, 3) is 20 across and 70 down, and its bar goes from y = 2 to y = 4
        Assert.Equal([("20", "70"), ("50", "40")], Dots(figure));
        var bars = Bars(figure);
        Assert.Equal([20, 80, 20, 60], bars[0][..4]);
        Assert.Equal([15, 80, 25, 80, 15, 60, 25, 60], bars[0][4..]);
        Assert.Equal([50, 60, 50, 20], bars[1][..4]);
    }

    [Fact]
    public void ErrorBars_WhenGivenUnevenEnds_ReachesFromLowerToUpper()
    {
        var plot = SquarePlot();
        plot.ErrorBars([2], [3], lower: [2.5], upper: [9]);

        Assert.Equal([20, 75, 20, 10], Bars(new SvgFigure(plot.ToSvg(100, 100)))[0][..4]);
    }

    [Fact]
    public void ErrorBars_WhenHorizontal_RunsAlongX()
    {
        var plot = SquarePlot();
        plot.ErrorBars([2], [3], margins: [1], horizontal: true);
        plot.ErrorBars([2], [3], lower: [1], upper: [7], horizontal: true);

        var bars = Bars(new SvgFigure(plot.ToSvg(100, 100)));

        Assert.Equal([10, 70, 30, 70, 10, 65, 10, 75, 30, 65, 30, 75], bars[0]);
        Assert.Equal([10, 70, 70, 70], bars[1][..4]);
    }

    [Fact]
    public void ErrorBars_WhenYIsLogarithmic_IsLongerBelowThePointThanAbove()
    {
        var plot = new Plot { Axes = false, LogY = true, XLimits = (0, 2), YLimits = (1, 100) };
        plot.ErrorBars([1], [50.5], margins: [49.5]);

        // 100 pixels hold two powers of ten, and the bar goes from 1 to 100, with its point near the top
        var figure = new SvgFigure(plot.ToSvg(100, 100));
        var bar = Bars(figure)[0];
        Assert.Equal([100, 0], [bar[1], bar[3]]);

        // log10(50.5) = 1.70329, so the point is 85.16 up
        Assert.Equal([("50", "14.84")], Dots(figure));
    }

    [Fact]
    public void ErrorBars_WhenTheAxesFitTheData_HaveRoomForTheBars()
    {
        var plot = new Plot();
        plot.ErrorBars([1, 2], [0, 0], margins: [5, 100]);
        plot.ErrorBars([1, 2], [0, 0], margins: [50, 1], horizontal: true);

        var figure = new SvgFigure(plot.ToSvg());

        var (left, top, right, bottom) = figure.Frame;
        foreach (var bar in Bars(figure))
        {
            Assert.All(bar.Chunk(2), end => Assert.InRange(end[0], left, right));
            Assert.All(bar.Chunk(2), end => Assert.InRange(end[1], top, bottom));
        }
    }

    [Fact]
    public void ErrorBars_WhenValuesAreMissing_LeavesOutThePointOrOnlyItsBar()
    {
        var plot = new Plot();
        plot.ErrorBars(
            [1, 2, 3, 4],
            [1, double.NaN, 3, 4],
            lower: [0, 0, double.NaN, 3],
            upper: [2, 9, 9, double.NaN]);

        var figure = new SvgFigure(plot.ToSvg());

        Assert.Equal(3, Dots(figure).Length);
        Assert.Single(Bars(figure));
        Assert.DoesNotContain("NaN", plot.ToSvg());
    }

    [Fact]
    public void ErrorBars_WhenLabelled_HaveADotWithABarInTheLegendInTheSameColor()
    {
        var plot = new Plot();
        plot.Line([0, 1], [0, 1]);
        plot.ErrorBars([0, 1], [0, 1], margins: [1, 1], label: "Measured");

        var figure = new SvgFigure(plot.ToSvg());

        Assert.NotNull(figure.Text("Measured"));
        Assert.All(figure.Shapes("circle"), dot => Assert.Equal($"{PlotColor.Rust}", (string?)dot.Attribute("fill")));
        var lines = figure.Shapes("path").Where(path => path.Attribute("stroke-width") is not null);
        Assert.Equal(
            [$"{PlotColor.Blue}", $"{PlotColor.Rust}", $"{PlotColor.Rust}"],
            lines.Select(line => (string?)line.Attribute("stroke")));
    }

    [Fact]
    public void ErrorBars_WhenTheyCannotBeDrawn_ThrowNamingThePositionAndLeavePlotUnchanged()
    {
        var plot = new Plot();
        var log = new Plot { LogX = true, LogY = true };

        AssertRejects("margins[1] is -1, but must be at least 0", () => plot.ErrorBars([1, 2], [1, 2], [1, -1]));
        AssertRejects("Expected 2 values, but got 1", () => plot.ErrorBars([1, 2], [1, 2], [1]));
        AssertRejects("Expected 2 values, but got 1", () => plot.ErrorBars([1, 2], [1], [1, 1]));
        AssertRejects("upper[0] is", () => plot.ErrorBars([1], [1], [0], [double.PositiveInfinity]));
        AssertRejects("Every point has a NaN", () => plot.ErrorBars([1], [double.NaN], [1]));

        // the distances 0.1 and 0.2 in place of the ends 4.9 and 5.2
        AssertRejects("lower[0] is 0.1 and upper[0] is 0.2, but 5", () => plot.ErrorBars([1], [5], [0.1], [0.2]));
        AssertRejects("lower[0] is 6 and upper[0] is 7", () => plot.ErrorBars([1], [5], [6], [7]));
        AssertRejects("lower[0] is 4", () => plot.ErrorBars([1], [5], [4], [7], horizontal: true));

        AssertRejects("y[0] - margins[0] is -1, but must be above 0", () => log.ErrorBars([1], [2], [3]));
        AssertRejects("x[0] - margins[0] is 0,", () => log.ErrorBars([1], [2], [1], horizontal: true));
        AssertRejects("lower[0] is 0,", () => log.ErrorBars([1], [2], [0], [3]));

        Assert.Empty(plot.Marks);
        Assert.Empty(log.Marks);
    }

    /// <summary>Each bar as its two ends, then the two ends of each cap. Its path is thinner than a line.</summary>
    private static double[][] Bars(SvgFigure figure) =>
    [
        .. figure.Shapes("path")
            .Where(path => (string?)path.Attribute("stroke-width") == "1.5")
            .SelectMany(path => SvgFigure.PathNumbers(path).Chunk(12))
    ];

    private static (string?, string?)[] Dots(SvgFigure figure) =>
        [.. figure.Shapes("circle").Select(dot => ((string?)dot.Attribute("cx"), (string?)dot.Attribute("cy")))];
}
