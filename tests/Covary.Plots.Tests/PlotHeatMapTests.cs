using System.Globalization;
using System.Text.RegularExpressions;
using Covary.Plots.Layout;
using Covary.Plots.Marks;

namespace Covary.Plots.Tests;

public class PlotHeatMapTests
{
    [Fact]
    public void HeatMap_WhenHeightIsX_DarkensFromLeftToRight()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => x, (0, 1), (0, 1));

        // there are 100 cells across and 32 shades, so half of the cells are in the upper 16 shades
        // the first shade covers everything. Cells 97, 98 and 99 are the last ones, because 31 / 32 is 0.969
        var layers = Layers(plot);
        Assert.Equal(32, layers.Length);
        Assert.StartsWith("M0 0H100V1H0ZM0 1H100V2H0Z", layers[0]);
        Assert.StartsWith("M50 0H100V1H50ZM50 1H100V2H50Z", layers[16]);
        Assert.StartsWith("M97 0H100V1H97Z", layers[31]);
    }

    [Fact]
    public void HeatMap_WhenTheHighestGroundIsLevel_IsDarkestThere()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => x < 0.5 ? 0 : 1, (0, 1), (0, 1));

        // every corner of the cells from 50 on has the greatest height, so they are in the last shade
        Assert.StartsWith("M50 0H100V1H50Z", Layers(plot)[31]);
    }

    [Fact]
    public void HeatMap_WhenHeightIsY_PutsTheHighestCellsInTheTopRows()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => y, (0, 1), (0, 1));

        // rows count upwards from the bottom of the plot
        Assert.Equal("M0 97H100V98H0ZM0 98H100V99H0ZM0 99H100V100H0Z", Layers(plot)[31]);
    }

    [Fact]
    public void HeatMap_WhenARowHasTwoHills_LeavesTheValleyBetweenThem()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => x * x, (-1, 1), (0, 1));

        // x^2 is above 16 / 32 beyond 0.707, which is 35.4 cells from the middle
        Assert.StartsWith("M0 0H15V1H0ZM85 0H100V1H85Z", Layers(plot)[16]);
    }

    [Fact]
    public void HeatMap_WhenNothingLiesOutsideIt_FillsTheAxes()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => x + y, (0, 5), (0, 10));

        var frame = new SvgFigure(plot.ToSvg()).Frame;
        var map = MapEdges(plot);
        Assert.Equal(frame.Left, map.Left, tolerance: 0.02);
        Assert.Equal(frame.Top, map.Top, tolerance: 0.02);
        Assert.Equal(frame.Right, map.Right, tolerance: 0.02);
        Assert.Equal(frame.Bottom, map.Bottom, tolerance: 0.02);

        // a dot past the right edge adds the usual space at both ends, 4% of the 10 between 0 and 10
        plot.Scatter([10], [5]);
        frame = new SvgFigure(plot.ToSvg()).Frame;
        map = MapEdges(plot);
        Assert.Equal(frame.Left + 0.4 / 10.8 * (frame.Right - frame.Left), map.Left, tolerance: 0.02);
        Assert.Equal(frame.Left + 5.4 / 10.8 * (frame.Right - frame.Left), map.Right, tolerance: 0.02);
        Assert.Equal(frame.Bottom, map.Bottom, tolerance: 0.02);
    }

    [Fact]
    public void HeatMap_WhenDrawn_HasAKeyWithEachLabelAtItsHeight()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => 10 * x, (0, 1), (0, 1));

        var figure = new SvgFigure(plot.ToSvg());

        // the key is 360 pixels tall, from 400 up to 40, so a step of 2 is 72. The digits start 4 lower
        Assert.Equal([404, 332, 260, 188, 116, 44], figure.TextPositions("start", "y"));
        Assert.All(figure.TextPositions("start"), x => Assert.InRange(x, figure.Frame.Right, figure.Width));

        // the palest band runs from top to bottom, and the darkest covers only the top 360 / 32 = 11.25 pixels of it
        var bands = figure.Shapes("path").TakeLast(HeatMap.Shades).ToArray();
        Assert.Matches("^M[0-9.]+ 40H[0-9.]+V400H", (string)bands[0].Attribute("d")!);
        Assert.Equal("#fff4e6", (string?)bands[0].Attribute("fill"));
        Assert.Matches("^M[0-9.]+ 40H[0-9.]+V51.25H", (string)bands[31].Attribute("d")!);
        Assert.Equal("#b04c06", (string?)bands[31].Attribute("fill"));
    }

    [Fact]
    public void HeatMap_WhenItsHeightsAreLong_HasRoomForTheirLabels()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => 1e6 * x, (0, 1), (0, 1));

        var figure = new SvgFigure(plot.ToSvg());

        var end = figure.TextPositions("start")[0] + PlotLayout.EstimateWidth("1000000", PlotLayout.FontSize);
        Assert.NotNull(figure.Text("1000000"));
        Assert.InRange(end, 0, figure.Width);
    }

    [Fact]
    public void HeatMap_WhenThereAreNoAxes_HasNoKey()
    {
        var plot = new Plot { Axes = false };
        plot.HeatMap((x, y) => x, (0, 1), (0, 1));

        Assert.Empty(new SvgFigure(plot.ToSvg()).Shapes("text"));
    }

    [Fact]
    public void HeatMap_WhenHeightIsConstant_UsesTheMiddleOfTheScale()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => 50, (0, 1), (0, 1));

        // the scale runs from 45 to 55, as an axis would, so 50 reaches shades 0 to 16
        Assert.Equal(17, Layers(plot).Length);
        Assert.Equal("50", new SvgFigure(plot.ToSvg()).Text("50").Value);
    }

    [Fact]
    public void HeatMap_WhenALineIsAddedLater_IsUnderneathIt()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => x, (0, 1), (0, 1));
        plot.Segment((0, 0), (1, 1));

        var clip = Assert.Single(new SvgFigure(plot.ToSvg()).Shapes("svg"));

        Assert.Equal(["g", "path"], clip.Elements().Select(shape => shape.Name.LocalName));
    }

    [Fact]
    public void HeatMap_WhenAHeightIsNotFinite_ThrowsNamingThePoint()
    {
        var plot = new Plot();

        // x = 1 is halfway across, and the first point there has y = 3
        var infinite = Assert.Throws<ArgumentException>(() => plot.HeatMap((x, y) => y / (x - 1), (0, 2), (3, 4)));
        var missing = Assert.Throws<ArgumentException>(() => plot.HeatMap((x, y) => Math.Sqrt(x + y), (-1, 1), (0, 1)));

        Assert.StartsWith("f(1, 3)", infinite.Message);
        Assert.StartsWith("f(-1, 0) is NaN", missing.Message);
        Assert.Empty(plot.Marks);
    }

    [Fact]
    public void HeatMap_WhenItCannotBePlaced_ThrowsNamingTheArgument()
    {
        var plot = new Plot();

        Assert.Throws<ArgumentException>("x", () => plot.HeatMap((x, y) => x, (1, 1), (0, 1)));
        Assert.Throws<ArgumentException>("y", () => plot.HeatMap((x, y) => x, (0, 1), (0, double.NaN)));
        Assert.Throws<ArgumentNullException>("f", () => plot.HeatMap(null!, (0, 1), (0, 1)));
    }

    [Fact]
    public void HeatMap_WhenThePlotHasOneAlready_Throws()
    {
        var plot = new Plot();
        plot.HeatMap((x, y) => x, (0, 1), (0, 1));

        Assert.Throws<InvalidOperationException>(() => plot.HeatMap((x, y) => y, (0, 1), (0, 1)));
    }

    /// <summary>The outline of the cells in each shade or above, measured in cells, from the palest shade up.</summary>
    private static string[] Layers(Plot plot) =>
        [.. new SvgFigure(plot.ToSvg()).Shapes("g").Single().Elements().Select(path => (string)path.Attribute("d")!)];

    /// <summary>The edges of the map in pixels. It is drawn as 100 by 100 cells, then scaled and moved.</summary>
    private static (double Left, double Top, double Right, double Bottom) MapEdges(Plot plot)
    {
        var transform = (string)new SvgFigure(plot.ToSvg()).Shapes("g").Single().Attribute("transform")!;
        var numbers = Regex.Matches(transform, @"-?[\d.]+")
            .Select(match => double.Parse(match.Value, CultureInfo.InvariantCulture))
            .ToArray();

        // translate(left bottom) scale(across up), where up is negative
        var (left, bottom, across, up) = (numbers[0], numbers[1], numbers[2], numbers[3]);

        return (left, bottom + 100 * up, left + 100 * across, bottom);
    }
}
