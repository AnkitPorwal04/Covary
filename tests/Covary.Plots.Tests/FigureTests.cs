using System.Xml.Linq;
using static Covary.Plots.Tests.PlotHelpers;

namespace Covary.Plots.Tests;

public class FigureTests
{
    [Fact]
    public void ToSvg_WhenPlotsAreSideBySide_GivesEveryFrameTheMarginsOfTheWidestLabels()
    {
        var figure = new Figure([PlotUpTo(10), PlotUpTo(100)]);

        var frames = Frames(figure.ToSvg());

        // the label "100" is 3 * 0.6 * 12 = 21.6 wide, so both frames start 26 + 21.6 + 8 = 55.6 into their 400 pixels
        // they end 20 before the next plot, and the 300 pixels down lose 40 to the title and 50 to the labels
        Assert.Equal([(55.6, 40, 380, 250), (455.6, 40, 780, 250)], frames);
    }

    [Fact]
    public void ToSvg_WhenAWidePlotIsAboveTwo_EndsWhereTheyDo()
    {
        var figure = new Figure([PlotUpTo(1e6)], [PlotUpTo(1), PlotUpTo(100)]);

        var frames = Frames(figure.ToSvg());

        var (wide, first, second) = (frames[0], frames[1], frames[2]);
        Assert.Equal((wide.Left, wide.Right), (first.Left, second.Right));
        Assert.Equal(wide.Bottom - wide.Top, first.Bottom - first.Top, tolerance: 0.02);
        Assert.Equal(300 + wide.Top, first.Top, tolerance: 0.02);
    }

    [Fact]
    public void ToSvg_WhenAHeatMapIsBelowAPlot_EndsBothFramesInTheSamePlace()
    {
        var map = new Plot();
        map.HeatMap((x, y) => x * y, (0, 1), (0, 1));

        var frames = Frames(new Figure([PlotUpTo(1)], [map]).ToSvg());

        // both leave room for the colour key, which only the map has
        Assert.Equal(frames[0].Right, frames[1].Right);
        Assert.True(frames[0].Right < 780);
    }

    [Theory]
    [InlineData(0, 58, 259, 349, 550)]
    [InlineData(1, 40, 241, 349, 550)]
    public void ToSvg_WhenOneRowHasALegend_KeepsAllTheFramesEquallyHigh(
        int row,
        double top1,
        double bottom1,
        double top2,
        double bottom2)
    {
        Plot[] plots = [PlotUpTo(1), PlotUpTo(1)];
        plots[row].LineAtX(0.5, label: "Half");

        var frames = Frames(new Figure([plots[0]], [plots[1]]).ToSvg());

        // the 600 pixels lose 40 to each title, 50 to the labels below each frame and 18 to the legend: 402 for two
        Assert.Equal((top1, bottom1), (frames[0].Top, frames[0].Bottom));
        Assert.Equal((top2, bottom2), (frames[1].Top, frames[1].Bottom));
    }

    [Fact]
    public void ToSvg_WhenLabelsAndLegendsAreRandom_LinesUpEveryFrame()
    {
        var random = new Random(6);
        for (var i = 0; i < 50; i++)
        {
            var columns = random.Next(1, 4);
            Plot[][] rows = [.. Enumerable.Range(0, random.Next(1, 4)).Select(_ => RandomRow(random, columns))];

            var frames = Frames(new Figure(rows).ToSvg(900, 900)).Chunk(columns).ToArray();

            Assert.All(frames, row => Assert.All(row, frame => Assert.Equal(row[0].Top, frame.Top)));
            Assert.All(frames, row => Assert.All(row, frame => Assert.Equal(row[0].Bottom, frame.Bottom)));
            Assert.All(frames, row => Assert.Equal(Sides(frames[0]), Sides(row)));

            var height = frames[0][0].Bottom - frames[0][0].Top;
            Assert.All(frames, row => Assert.Equal(height, row[0].Bottom - row[0].Top, tolerance: 0.03));
            Assert.Equal(900 - 50, frames[^1][0].Bottom, tolerance: 0.02);
        }

        static IEnumerable<(double, double)> Sides((double Left, double Top, double Right, double Bottom)[] row) =>
            row.Select(frame => (frame.Left, frame.Right));
    }

    [Fact]
    public void ToSvg_WhenThereIsOnePlot_DrawsItAsItIsAlone()
    {
        var plot = PlotUpTo(100);
        plot.Title = "Alone";

        var inside = Assert.Single(Plots(new Figure([plot]).ToSvg(800, 450)));
        inside.SetAttributeValue("x", null);
        inside.SetAttributeValue("y", null);

        Assert.Equal(XElement.Parse(plot.ToSvg(800, 450)).ToString(), inside.ToString());
    }

    [Fact]
    public void ToSvg_WhenTheFigureHasATitle_MovesThePlotsDown()
    {
        var figure = new Figure([PlotUpTo(1)]);
        var before = Assert.Single(Frames(figure.ToSvg(height: 300)));
        figure.Title = "Both";
        var after = Assert.Single(Frames(figure.ToSvg(height: 300)));

        Assert.Equal((before.Top + 36, before.Bottom), (after.Top, after.Bottom));
        Assert.NotNull(new SvgFigure(figure.ToSvg()).Text("Both"));
    }

    [Fact]
    public void ToSvg_WhenAPlotHasNoAxes_PutsItInTheMiddleOfTheSpaceOfAFrame()
    {
        var picture = SquarePlot();
        picture.Segment((0, 0), (10, 10));

        var frames = Frames(new Figure([PlotUpTo(100), picture]).ToSvg());

        // a frame has 324.4 by 210 pixels, as above, and the picture is square
        var (left, top, right, bottom) = frames[1];
        Assert.Equal((40, 250), (top, bottom));
        Assert.Equal(210, right - left, tolerance: 0.01);
        Assert.Equal((455.6 + 780) / 2, (left + right) / 2, tolerance: 0.01);
    }

    [Theory]
    [InlineData(20, 1)] // the scale cuts the height
    [InlineData(1, 20)] // the scale cuts the width
    public void ToSvg_WhenAPlotHasEqualScales_PutsItInTheMiddleAndLevelWithItsNeighbour(double width, double height)
    {
        var equal = new Plot { EqualScales = true, XLimits = (0, width), YLimits = (0, height) };

        var svg = new Figure([PlotUpTo(100), equal]).ToSvg(1200, 600);

        var frames = Frames(svg);
        Assert.Equal(frames[0].Top, frames[1].Top);

        // its place goes from 600 to 1200
        var place = Plots(svg)[1];
        Assert.Equal(900, (double)place.Attribute("x")! + (double)place.Attribute("width")! / 2, tolerance: 0.01);
    }

    [Fact]
    public void ToSvg_WhenOnePlotHasALongTitle_WritesAllTheirTitlesInItsSize()
    {
        var (first, second) = (PlotUpTo(1), PlotUpTo(1));
        (first.Title, second.Title) = ("Short", "A title that is far too long for 200 pixels");

        var figure = new SvgFigure(new Figure([first, second]).ToSvg(400));

        Assert.Equal("11", (string?)figure.Text(first.Title).Attribute("font-size"));
        Assert.Equal("11", (string?)figure.Text(second.Title).Attribute("font-size"));
    }

    [Fact]
    public void ToSvg_WhenFramesAreLow_LeavesOutLabelsThatWouldTouch()
    {
        var plot = PlotUpTo(1);

        // each frame is 150 - 90 = 60 pixels high, and a label needs 16
        var svg = new Figure([plot], [plot], [plot]).ToSvg(height: 450);

        foreach (var element in Plots(svg))
        {
            var labels = new SvgFigure($"{element}").TextPositions("end", "y");
            Assert.InRange(labels.Length, 2, 4);
            Assert.All(labels.Zip(labels.Skip(1)), pair => Assert.True(pair.First - pair.Second >= 16));
        }
    }

    [Fact]
    public void ToSvg_WhenAPlotIsEmpty_SaysWhichOne()
    {
        var figure = new Figure([PlotUpTo(1)], [PlotUpTo(1), PlotUpTo(1), new Plot()]);

        var error = Assert.Throws<InvalidOperationException>(() => figure.ToSvg());
        Assert.Equal(
            "rows[1][2]: Add something to the plot, or set both limits, before drawing it",
            error.Message);
    }

    [Fact]
    public void ToSvg_WhenDrawn_HasAWhiteBackgroundBehindThePlots()
    {
        var background = XElement.Parse(new Figure([PlotUpTo(1)]).ToSvg()).Elements().First();

        Assert.Equal("rect", background.Name.LocalName);
        Assert.Equal(["100%", "100%", "#fff"], background.Attributes().Select(attribute => attribute.Value));
    }

    [Fact]
    public void ToSvg_WhenPlotsAreClippedOrShaded_HasNoIdThatCouldClash()
    {
        var map = new Plot();
        map.HeatMap((x, y) => x * y, (0, 1), (0, 1));

        var root = XElement.Parse(new Figure([map, map]).ToSvg());

        var attributes = root.DescendantsAndSelf().Attributes();
        Assert.DoesNotContain(attributes, a => a.Name.LocalName is "id" or "href" || a.Value.Contains("url("));
    }

    [Fact]
    public void Figure_WhenTheArrayChangesLater_KeepsItsPlots()
    {
        Plot[] row = [PlotUpTo(1)];
        var figure = new Figure(row);
        var before = figure.ToSvg();

        row[0] = PlotUpTo(100);

        Assert.Equal(before, figure.ToSvg());
    }

    [Fact]
    public void Figure_WhenItCannotBeDrawn_Throws()
    {
        AssertRejects("At least one row", () => new Figure());
        AssertRejects("rows[1] must have at least one plot", () => new Figure([PlotUpTo(1)], []));
        AssertRejects("rows[0] must have at least one plot", () => new Figure([PlotUpTo(1), null!]));

        var figure = new Figure([PlotUpTo(1), PlotUpTo(1)]);
        AssertRejects("A width of 190 leaves no room for the plots", () => figure.ToSvg(190));
        AssertRejects("A height of 100 leaves no room for the plots", () => figure.ToSvg(height: 100));
        Assert.Throws<InvalidOperationException>(() => new Figure([new Plot()]).ToSvg());
    }

    /// <summary>A plot whose y axis goes from 0 to this, which decides how wide its labels are.</summary>
    private static Plot PlotUpTo(double height) => new() { XLimits = (0, 1), YLimits = (0, height) };

    private static Plot[] RandomRow(Random random, int columns) =>
    [
        .. Enumerable.Range(0, columns).Select(_ =>
        {
            var plot = PlotUpTo(Math.Pow(10, random.Next(0, 9)));
            for (var i = random.Next(0, 4); i > 0; i--) plot.LineAtX(0.5, label: "Line");

            return plot;
        })
    ];

    private static XElement[] Plots(string svg) =>
        [.. XElement.Parse(svg).Elements().Where(element => element.Name.LocalName == "svg")];

    /// <summary>The edges of each frame, measured from the corner of the whole figure.</summary>
    private static (double Left, double Top, double Right, double Bottom)[] Frames(string svg) =>
    [
        .. Plots(svg).Select(plot =>
        {
            var (x, y) = ((double)plot.Attribute("x")!, (double)plot.Attribute("y")!);
            var (left, top, right, bottom) = new SvgFigure($"{plot}").Frame;

            return (Round(x + left), Round(y + top), Round(x + right), Round(y + bottom));
        })
    ];

    private static double Round(double pixel) => Math.Round(pixel, 2);
}
