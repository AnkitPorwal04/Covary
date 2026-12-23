namespace Covary.Plots.Tests;

public class PlotAxisTests
{
    [Fact]
    public void YLimits_WhenSet_FixesTheAxisAndClipsTheSeries()
    {
        var plot = new Plot { YLimits = (0, 1) };
        plot.Line([10, 20], [0.5, 1e300]);

        var figure = new SvgFigure(plot.ToSvg());
        var clip = Assert.Single(figure.Shapes("svg"));
        var line = Assert.Single(figure.Lines);

        // the data is 360 pixels tall, from 40 to 400 down the page, so 0.5 is at 220
        Assert.Equal("40", (string?)clip.Attribute("y"));
        Assert.Equal("360", (string?)clip.Attribute("height"));
        Assert.Equal(
            $"{(string?)clip.Attribute("x")} 40 {(string?)clip.Attribute("width")} 360",
            (string?)clip.Attribute("viewBox"));
        Assert.Contains(clip.Descendants(), shape => shape.Attribute("stroke-width") is not null);
        Assert.Equal(220, line[1]);
        Assert.NotNull(figure.Text("0.0"));
        Assert.NotNull(figure.Text("1.0"));
    }

    [Fact]
    public void XLimits_WhenSet_FixesTheAxisExactly()
    {
        var plot = new Plot { XLimits = (0, 100) };
        plot.Line([25, 1000], [0, 1]);

        var figure = new SvgFigure(plot.ToSvg());

        // 25 is a quarter of the way from 0 to 100
        var (left, _, right, _) = figure.Frame;
        Assert.Equal(left + (right - left) / 4, Assert.Single(figure.Lines)[0], tolerance: 0.01);
    }

    [Fact]
    public void YLimits_WhenZeroIsOutside_CutsTheBarsOff()
    {
        var plot = new Plot { YLimits = (1, 3) };
        plot.Bars([1, 2], [2, 3]);

        // 1 to 3 is 360 pixels, or 180 each, so 2 is at 220 and 0 is 180 below the bottom at 400
        Assert.Equal([580, 220], new SvgFigure(plot.ToSvg()).Bars[0][1..3]);
    }

    [Fact]
    public void YLimits_WhenBothEndsAreFarOutside_KeepsWhereTheLineCrosses()
    {
        var plot = new Plot { YLimits = (0, 1) };
        plot.Line([0, 1], [-1e4, 1e8]);

        var line = Assert.Single(new SvgFigure(plot.ToSvg()).Lines);

        // the line reaches 0 at x = 1e4 / (1e8 + 1e4) = 0.0001, which is the left end to within a few pixels
        var (x0, y0, x1, y1) = (line[0], line[1], line[2], line[3]);
        var crossing = x0 + (x1 - x0) * (y0 - 400) / (y0 - y1);
        Assert.InRange(crossing, x0, x0 + 3);
    }

    [Fact]
    public void ToSvg_WhenThePlotIsLow_KeepsYLabelsApart()
    {
        var plot = new Plot { XLimits = (0, 1), YLimits = (0, 10) };

        var positions = new SvgFigure(plot.ToSvg(height: 130)).TextPositions("end", "y");

        // 40 of the pixels are left for the data, so labels for 0, 2, 4 and so on would be 8 apart
        // every second one is 16 apart: 0, 4 and 8
        Assert.Equal(3, positions.Length);
        Assert.Equal(16, positions[0] - positions[1], tolerance: 0.01);
    }

    [Fact]
    public void Axes_WhenFalse_GivesXAndYTheSameScaleAndCutsTheFigureToFit()
    {
        var plot = new Plot { Title = "A square", Axes = false, XLimits = (0, 10), YLimits = (0, 10) };
        plot.Line([0, 10], [0, 10]);

        var figure = new SvgFigure(plot.ToSvg(width: 300, height: 100));

        // 10 units have to fit in 100 pixels, so each is 10 pixels both ways and the spare 200 are left out
        Assert.Equal((0, 0, 100, 100), figure.Frame);
        Assert.Equal([0, 100, 100, 0], Assert.Single(figure.Lines));
        Assert.Equal(100, figure.Width);
        Assert.Empty(figure.Shapes("text"));
        Assert.Empty(figure.GridLines);
        Assert.Equal("A square", Assert.Single(figure.Shapes("title")).Value);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 1)]
    [InlineData(double.NaN, 1)]
    [InlineData(0, double.PositiveInfinity)]
    public void Limits_WhenRangeIsUnusable_ThrowAndKeepTheOldLimits(double min, double max)
    {
        var plot = new Plot { XLimits = (0, 1), YLimits = (0, 1) };

        Assert.Throws<ArgumentException>(() => plot.XLimits = (min, max));
        Assert.Throws<ArgumentException>(() => plot.YLimits = (min, max));

        Assert.Equal((0, 1), plot.XLimits);
        Assert.Equal((0, 1), plot.YLimits);
    }

    [Fact]
    public void ToSvg_WhenDrawn_PlacesAGridLineAtEachLabel()
    {
        var plot = new Plot();
        plot.Line([0, 3], [10, 20]);

        var figure = new SvgFigure(plot.ToSvg());

        var xLabels = figure.TextPositions(anchor: "middle");
        var yLabels = figure.TextPositions(anchor: "end", axis: "y");

        // the vertical lines come first, as x, top and bottom. The horizontal ones are left, y and right
        var vertical = figure.GridLines[..xLabels.Length].Select(line => line[0]);
        var horizontal = figure.GridLines[xLabels.Length..].Select(line => line[1]);

        Assert.Equal(xLabels, vertical);
        Assert.Equal(yLabels.Length, horizontal.Count());

        // the text sits 4 pixels lower than its line
        Assert.All(yLabels.Zip(horizontal), pair => Assert.Equal(pair.First, pair.Second + 4, tolerance: 0.02));
    }

    [Theory]
    [InlineData(800)]
    [InlineData(375)] // a phone
    public void ToSvg_WhenXIsUnixSeconds_KeepsTwoOrMoreLabelsThatDoNotTouch(int width)
    {
        // ten digits at 0.6 * 12 pixels each
        const double labelWidth = 72;

        // many lengths of time, so that the step rounds up by different amounts
        for (var seconds = 1000; seconds < 10000; seconds += 100)
        {
            var plot = new Plot();
            plot.Line([1.7e9 + seconds / 3.0, 1.7e9 + seconds * 4 / 3.0], [0, 1]);

            var centers = new SvgFigure(plot.ToSvg(width)).TextPositions(anchor: "middle");

            Assert.True(centers.Length >= 2, $"{seconds} seconds has {centers.Length} labels");
            Assert.All(centers.Zip(centers.Skip(1)), pair => Assert.True(pair.Second - pair.First > labelWidth));
        }
    }

    [Fact]
    public void ToSvg_WhenLabelsDoNotAllFit_KeepsTheOneAtZero()
    {
        var plot = new Plot();
        plot.Line([-3000, 3000], [0, 1]);

        // there is a tick every 1000, but this narrow figure only has room for every second one
        var figure = new SvgFigure(plot.ToSvg(width: 360));

        Assert.NotNull(figure.Text("-2000"));
        Assert.NotNull(figure.Text("0"));
        Assert.NotNull(figure.Text("2000"));
        Assert.Equal(3, figure.TextPositions(anchor: "middle").Length);
    }

    [Fact]
    public void ToSvg_WhenLabelsAreLong_KeepsThemInsideTheFigure()
    {
        // the y labels are one digit, so the x labels decide the left margin
        var plot = new Plot { YLimits = (0, 6) };
        plot.Line([1, 1 + 2e-12], [0, 6]);

        var figure = new SvgFigure(plot.ToSvg(width: 375));

        // "1.0000000000005" is 15 characters at 0.6 * 12 pixels each, so half of one is 54
        var centers = figure.TextPositions(anchor: "middle");
        Assert.True(centers[0] >= 54);
        Assert.True(centers[^1] <= 375 - 54);
    }

    [Theory]
    [InlineData(7, 7)]
    [InlineData(0, 0)]
    [InlineData(1, 1 + 1e-15)]
    [InlineData(1, 1 + 1e-9)]
    [InlineData(0, 5e-324)]
    [InlineData(-1e300, 1e300)]
    public void ToSvg_WhenRangeIsConstantOrExtreme_StaysFiniteAndLabelsDiffer(double first, double second)
    {
        var plot = new Plot();
        plot.Line([0, 1], [first, second]);

        var svg = plot.ToSvg();
        var figure = new SvgFigure(svg);
        var labels = figure.Shapes("text")
            .Where(t => (string?)t.Attribute("text-anchor") == "end")
            .Select(t => t.Value)
            .ToArray();

        Assert.DoesNotContain("NaN", svg);
        Assert.DoesNotContain("Infinity", svg);
        Assert.True(labels.Length >= 2);
        Assert.Equal(labels.Length, labels.Distinct().Count());
    }
}
