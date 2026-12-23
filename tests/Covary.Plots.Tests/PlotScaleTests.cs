using Covary.Plots.Marks;

namespace Covary.Plots.Tests;

public class PlotScaleTests
{
    [Theory]
    [InlineData(10, 2)]
    [InlineData(1, 5)]
    [InlineData(3, 3)]
    public void EqualScales_WhenTrue_GivesOneUnitTheSameLengthBothWays(double width, double height)
    {
        var plot = new Plot { EqualScales = true, XLimits = (0, width), YLimits = (0, height) };
        plot.Segment((0, 0), (1, 1));

        var figure = new SvgFigure(plot.ToSvg());
        var (left, top, right, bottom) = figure.Frame;

        // one of the two sides still has all the room it had
        var before = new SvgFigure(new Plot { XLimits = (0, width), YLimits = (0, height) }.ToSvg());
        Assert.Equal((right - left) / width, (bottom - top) / height, tolerance: 0.01);
        Assert.True(right - left == before.Frame.Right - left || bottom == before.Frame.Bottom);
    }

    [Fact]
    public void EqualScales_WhenTheDataIsWide_CutsTheHeightOfTheFigure()
    {
        var plot = new Plot { EqualScales = true, XLabel = "x", XLimits = (0, 10), YLimits = (0, 2) };

        var figure = new SvgFigure(plot.ToSvg());

        // 50 pixels are left under the data for the labels, as in any other figure
        Assert.Equal(800, figure.Width);
        Assert.Equal(50, figure.Height - figure.Frame.Bottom, tolerance: 1);
        Assert.Equal(figure.Height - 10, (double)figure.Text("x").Attribute("y")!, tolerance: 1);
    }

    [Fact]
    public void EqualScales_WhenThereIsAHeatMap_KeepsItsKeyBesideTheData()
    {
        var plot = new Plot { EqualScales = true };
        plot.HeatMap((x, y) => x, (0, 1), (0, 1));
        var stretched = new Plot();
        stretched.HeatMap((x, y) => x, (0, 1), (0, 1));

        var figure = new SvgFigure(plot.ToSvg());
        var before = new SvgFigure(stretched.ToSvg());

        // the space to the right of the data does not change, to within the rounding of the width to whole pixels
        Assert.True(figure.Width < before.Width);
        Assert.Equal(KeyOffset(before), KeyOffset(figure), tolerance: 0.01);
        Assert.Equal(before.Width - before.Frame.Right, figure.Width - figure.Frame.Right, tolerance: 1);

        static double KeyOffset(SvgFigure figure) => figure.TextPositions("start")[0] - figure.Frame.Right;
    }

    [Fact]
    public void EqualScales_WhenAHeatMapIsWide_CutsItsKeyToTheHeightOfTheData()
    {
        var plot = new Plot { EqualScales = true };
        plot.HeatMap((x, y) => x, (0, 4), (0, 1));

        var figure = new SvgFigure(plot.ToSvg());

        // the palest band of the key runs from its top to its bottom. The numbers are its left, top, right and bottom
        var key = SvgFigure.PathNumbers(figure.Shapes("path").TakeLast(HeatMap.Shades).First());
        Assert.Equal((figure.Frame.Top, figure.Frame.Bottom), (key[1], key[3]));
    }

    [Fact]
    public void EqualScales_WhenTheDataIsNarrow_LeavesRoomForTheTitleAndLegend()
    {
        const string title = "Height above the ground over the first second";
        const string label = "The first of the two solutions";
        var plot = new Plot { EqualScales = true, Title = title, XLimits = (0, 1), YLimits = (0, 10) };
        plot.Line([0, 1], [0, 10], label);

        var figure = new SvgFigure(plot.ToSvg());

        // a letter is about 0.6 of the font size wide. The title is centred, and the legend starts at its x
        var size = (double)figure.Text(title).Attribute("font-size")!;
        Assert.True(0.6 * size * title.Length <= figure.Width);
        Assert.True((double)figure.Text(label).Attribute("x")! + 0.6 * 12 * label.Length <= figure.Width);
    }

    [Fact]
    public void EqualScales_WhenOnlyTheLegendIsWide_LeavesRoomForAllOfIt()
    {
        const string label = "The first of the two solutions";
        var plot = new Plot { EqualScales = true, XLimits = (0, 1), YLimits = (0, 10) };
        plot.Line([0, 1], [0, 10], label);

        var figure = new SvgFigure(plot.ToSvg());

        // the width is rounded to a whole pixel
        var end = (double)figure.Text(label).Attribute("x")! + 0.6 * 12 * label.Length;
        Assert.InRange(end, 0, figure.Width + 0.5);
    }

    [Fact]
    public void EqualScales_WhenTheDataIsNarrow_KeepsXTickLabelsApart()
    {
        var plot = new Plot { EqualScales = true, XLimits = (0, 3), YLimits = (0, 10) };

        // the step is 0.5, which is about 18 pixels, and a label such as 0.5 is about 22 wide
        var positions = new SvgFigure(plot.ToSvg()).TextPositions("middle");

        Assert.True(positions.Length >= 2);
        Assert.All(positions.Zip(positions.Skip(1)), pair => Assert.True(pair.Second - pair.First > 22));
    }

    [Fact]
    public void EqualScales_WhenTheDataIsNarrow_KeepsTheWholeXLabelInTheFigure()
    {
        const string label = "Distance from the wall in metres";
        var plot = new Plot { EqualScales = true, XLabel = label };
        plot.Segment((0, 0), (1, 10));

        var figure = new SvgFigure(plot.ToSvg());

        var middle = (double)figure.Text(label).Attribute("x")!;
        Assert.True(figure.Width < 800);
        Assert.InRange(middle, 0.3 * 12 * label.Length, figure.Width - 0.3 * 12 * label.Length);
    }

    [Fact]
    public void EqualScales_WhenTheDataIsLow_KeepsTheWholeYLabelInTheFigure()
    {
        const string label = "Height above the ground in metres";
        var plot = new Plot { EqualScales = true, YLabel = label };
        plot.Segment((0, 0), (30, 1));

        var figure = new SvgFigure(plot.ToSvg());

        // it is turned on its side, so its length counts up the figure
        var middle = (double)figure.Text(label).Attribute("y")!;
        Assert.True(figure.Height < 450);
        Assert.InRange(middle, 0.3 * 12 * label.Length, figure.Height - 0.3 * 12 * label.Length);
    }

    [Fact]
    public void EqualScales_WhenTheTextIsWiderThanTheFigure_KeepsTheWidthAskedFor()
    {
        var text = new string('a', 100);
        var plot = new Plot { EqualScales = true, Title = text, XLabel = text, XLimits = (0, 1), YLimits = (0, 10) };

        var figure = new SvgFigure(plot.ToSvg(width: 300));

        Assert.Equal(300, figure.Width);
        Assert.Equal(["150", "150"], figure.Shapes("text").Where(shape => shape.Value == text)
            .Select(shape => (string?)shape.Attribute("x")));
    }

    [Fact]
    public void EqualScales_WhenTheDataIsLow_KeepsLabelsApart()
    {
        var plot = new Plot { EqualScales = true };
        plot.HeatMap((x, y) => 6 * y, (0, 20), (0, 1.2));

        var figure = new SvgFigure(plot.ToSvg());

        // the labels up the y axis and beside the key. They are 12 pixels tall
        foreach (var anchor in new[] { "end", "start" })
        {
            var positions = figure.TextPositions(anchor, "y");
            Assert.True(positions.Length >= 2);
            Assert.All(positions.Zip(positions.Skip(1)), pair => Assert.True(pair.First - pair.Second > 12));
        }
    }

    [Fact]
    public void EqualScales_WhenOneSideWouldBeTooThin_Throws()
    {
        var plot = new Plot { EqualScales = true, XLimits = (0, 1000), YLimits = (0, 1) };

        // 1000 units share about 700 pixels, so 1 unit has less than a pixel
        var error = Assert.Throws<InvalidOperationException>(() => plot.ToSvg());
        Assert.Equal(
            "With equal scales, 1000 across and 1 up leave under 24 pixels one way. Draw it larger, or set limits",
            error.Message);
    }

    [Fact]
    public void EqualScales_WhenThereAreNoAxes_ChangesNothing()
    {
        var plot = new Plot { Axes = false };
        plot.Circle((0, 0), 1);
        var before = plot.ToSvg();

        plot.EqualScales = true;

        Assert.Equal(before, plot.ToSvg());
    }
}
