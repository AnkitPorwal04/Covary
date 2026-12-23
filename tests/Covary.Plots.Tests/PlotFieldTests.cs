using System.Xml.Linq;

namespace Covary.Plots.Tests;

public class PlotFieldTests
{
    [Fact]
    public void VectorField_WhenEveryArrowIsTheSame_PutsOneInTheMiddleOfEachCell()
    {
        var plot = GridPlot();
        plot.VectorField((x, y) => (100, 0), (0, 17), (0, 13));

        var arrows = Arrows(plot);

        // a cell is 10 pixels wide. An arrow fills 9 of them, but 1.5 of those are for the round end of its line
        // the first is in the lower left corner
        Assert.Equal(17 * 13, arrows.Length);
        Assert.Equal(((1.25, 125), (8.75, 125)), arrows[0]);
        Assert.Equal(((161.25, 5), (168.75, 5)), arrows[^1]);
    }

    [Fact]
    public void VectorField_WhenAnArrowPointsUpAndRight_GoesUpThePage()
    {
        var plot = GridPlot();
        plot.VectorField((x, y) => (3, 4), (0, 17), (0, 13));

        // (3, 4) has length 5, so 7.5 pixels along it are 4.5 across and 6 up. SVG measures y downwards
        Assert.All(Arrows(plot), arrow =>
        {
            Assert.Equal(4.5, arrow.Tip.X - arrow.Start.X, tolerance: 0.02);
            Assert.Equal(-6, arrow.Tip.Y - arrow.Start.Y, tolerance: 0.02);
        });
    }

    [Fact]
    public void VectorField_WhenLengthsDiffer_KeepsThemInProportionToTheLongest()
    {
        var plot = GridPlot();
        plot.VectorField((x, y) => (x, 0), (0, 17), (0, 13));

        // the longest is at x = 16.5 and has 7.5 pixels, so the one at x has 7.5 * x / 16.5
        // that is under a pixel at 0.5 and 1.5, so two of the 17 columns are not drawn
        var arrows = Arrows(plot);
        Assert.Equal(15 * 13, arrows.Length);
        Assert.All(arrows, arrow =>
        {
            var x = (arrow.Start.X + arrow.Tip.X) / 2 / 10;
            Assert.Equal(7.5 * x / 16.5, Length(arrow), tolerance: 0.02);
        });
    }

    [Theory]
    [InlineData(17, 6.5)]
    [InlineData(8.5, 13)]
    public void VectorField_WhenCellsAreNotSquare_FitsTheShorterSide(double width, double height)
    {
        var plot = GridPlot();
        plot.VectorField((x, y) => (0, 1), (0, width), (0, height));

        // the field covers half of the plot, so one side of a cell is 5 pixels, and an arrow has 0.9 * 5 - 1.5 = 3
        Assert.Equal(17 * 13, Arrows(plot).Length);
        Assert.All(Arrows(plot), arrow => Assert.Equal(3, Length(arrow), tolerance: 0.02));
    }

    [Fact]
    public void VectorField_WhenCellsAreTiny_DrawsNoArrows()
    {
        var plot = GridPlot();
        plot.VectorField((x, y) => (1, 0), (0, 1), (0, 1));

        Assert.Empty(Arrows(plot));
    }

    [Fact]
    public void VectorField_WhenAnArrowIsShort_StillHasALineBehindItsHead()
    {
        var plot = GridPlot();
        plot.VectorField((x, y) => (x, 0), (0, 17), (0, 13));

        // the head is 40% of the arrow, and the line is the rest
        var lines = Assert.Single(new SvgFigure(plot.ToSvg(170, 130)).Lines).Chunk(4);
        Assert.All(Arrows(plot).Zip(lines), pair =>
            Assert.Equal(0.6 * Length(pair.First), pair.Second[2] - pair.Second[0], tolerance: 0.02));
    }

    [Fact]
    public void VectorField_WhenAnArrowIsZero_LeavesItOut()
    {
        var plot = GridPlot();
        plot.VectorField((x, y) => x < 1 ? (0, 0) : (1, 1), (0, 17), (0, 13));
        var still = GridPlot();
        still.VectorField((x, y) => (0, 0), (0, 17), (0, 13));

        Assert.Equal(16 * 13, Arrows(plot).Length);
        Assert.Empty(Arrows(still));
        Assert.DoesNotContain("NaN", still.ToSvg());
    }

    [Fact]
    public void VectorField_WhenAnArrowIsNaN_LeavesItOut()
    {
        // x / |x| has no value at the origin, which is in the middle cell
        var plot = new Plot();
        plot.VectorField((x, y) => (x / double.Hypot(x, y), y / double.Hypot(x, y)), (-1, 1), (-1, 1));

        Assert.Equal(17 * 13 - 1, Arrows(plot).Length);
        Assert.DoesNotContain("NaN", plot.ToSvg());
    }

    [Fact]
    public void VectorField_WhenAValueIsInfinite_ThrowsNamingThePoint()
    {
        var plot = new Plot();

        // the first arrow of 17 by 13 is at (0.5, 0.5)
        var across = Assert.Throws<ArgumentException>(
            () => plot.VectorField((x, y) => (1 / (x - 0.5), 0), (0, 17), (0, 13)));
        var up = Assert.Throws<ArgumentException>(
            () => plot.VectorField((x, y) => (0, 1 / (x - 0.5)), (0, 17), (0, 13)));

        Assert.StartsWith("f(0.5, 0.5) is", across.Message);
        Assert.StartsWith("f(0.5, 0.5) is", up.Message);
        Assert.Empty(plot.Marks);
    }

    [Fact]
    public void SlopeField_WhenSlopesDiffer_HasArrowsOfEqualLength()
    {
        var plot = GridPlot();
        plot.SlopeField((x, y) => (x - 8.5) * y, (0, 17), (0, 13));

        // they all point right, because x increases along a solution
        var arrows = Arrows(plot);
        Assert.Equal(17 * 13, arrows.Length);
        Assert.All(arrows, arrow => Assert.Equal(7.5, Length(arrow), tolerance: 0.02));
        Assert.All(arrows, arrow => Assert.True(arrow.Tip.X > arrow.Start.X));
    }

    [Fact]
    public void SlopeField_WhenTheSlopeIsInfinite_LeavesTheArrowOut()
    {
        // y' = -x / y goes round in circles, which are upright where they cross the x axis
        var plot = new Plot { EqualScales = true };
        plot.SlopeField((x, y) => -x / y, (-2, 2), (-2, 2));

        // so the middle row is empty, with infinite slopes on both sides of 0 / 0
        var arrows = Arrows(plot);
        var (_, top, _, bottom) = new SvgFigure(plot.ToSvg()).Frame;
        Assert.Equal(17 * 12, arrows.Length);
        Assert.All(arrows, arrow =>
            Assert.True(Math.Abs((arrow.Start.Y + arrow.Tip.Y) / 2 - (top + bottom) / 2) > 20));
        Assert.DoesNotContain("NaN", plot.ToSvg());
    }

    [Theory]
    [InlineData(30)]
    [InlineData(-30)]
    public void SlopeField_WhenTheAxesHaveDifferentScales_RunsAlongItsSolutions(double rise)
    {
        var plot = new Plot();
        plot.SlopeField((x, y) => rise, (0, 1), (0, 100));

        // y = 50 + rise * x solves y' = rise, and its slope on the page depends on both scales
        plot.Segment((0, 50), (1, 50 + rise));
        var solution = new SvgFigure(plot.ToSvg()).Lines[^1];
        var slope = (solution[3] - solution[1]) / (solution[2] - solution[0]);

        Assert.All(Arrows(plot), arrow =>
            Assert.Equal(slope, (arrow.Tip.Y - arrow.Start.Y) / (arrow.Tip.X - arrow.Start.X), tolerance: 0.002));
    }

    [Fact]
    public void VectorField_WhenScalesAreEqual_IsPerpendicularToTheContours()
    {
        var plot = new Plot { EqualScales = true };
        plot.VectorField((x, y) => (1, 2), (0, 6), (0, 2));

        // x + 2 * y rises fastest along (1, 2), and is level along (2, -1)
        plot.Segment((0, 1), (2, 0));
        var contour = new SvgFigure(plot.ToSvg()).Lines[^1];

        Assert.All(Arrows(plot), arrow =>
        {
            var dot = (arrow.Tip.X - arrow.Start.X) * (contour[2] - contour[0])
                + (arrow.Tip.Y - arrow.Start.Y) * (contour[3] - contour[1]);
            var cosine = dot / Length(arrow) / double.Hypot(contour[2] - contour[0], contour[3] - contour[1]);
            Assert.Equal(0, cosine, tolerance: 0.002);
        });
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void VectorField_WhenAContourHasALabel_LeavesItEasyToRead(bool contoursFirst)
    {
        var plot = new Plot { EqualScales = true };
        if (contoursFirst) plot.Contours((x, y) => x, (0, 5), (0, 5));
        plot.VectorField((x, y) => (1, 0), (0, 5), (0, 5));
        if (!contoursFirst) plot.Contours((x, y) => x, (0, 5), (0, 5));

        var clip = new SvgFigure(plot.ToSvg()).Shapes("svg").Single();
        var labels = clip.Elements().Where(shape => shape.Name.LocalName == "text")
            .Select(text => (X: (double)text.Attribute("x")!, Y: (double)text.Attribute("y")! - 4)).ToArray();
        var arrows = Arrows(plot);

        // a digit is about 7 pixels wide and 9 tall
        Assert.Equal(4, labels.Length);
        Assert.InRange(arrows.Length, 17 * 13 - 12, 17 * 13 - 1);
        Assert.All(arrows, arrow => Assert.DoesNotContain(labels, label =>
            arrow.Start.X < label.X + 4 && arrow.Tip.X > label.X - 4 && Math.Abs(arrow.Tip.Y - label.Y) < 5));
    }

    [Fact]
    public void VectorField_WhenAContourLabelHasNoRoom_KeepsTheArrowsThere()
    {
        var plot = GridPlot();
        plot.Contours((x, y) => 1e6 * x, (0, 17), (0, 13));
        plot.VectorField((x, y) => (1, 0), (0, 17), (0, 13));

        // the line at 15000000 is 20 pixels from the right edge, and half of its label is about 29 wide
        var svg = plot.ToSvg(170, 130);
        Assert.Contains(">5000000<", svg);
        Assert.DoesNotContain(">15000000<", svg);

        // so the last three columns are complete, and only arrows under 5000000 are left out
        var arrows = Arrows(plot);
        Assert.Equal(3 * 13, arrows.Count(arrow => arrow.Start.X > 140));
        Assert.True(arrows.Length < 17 * 13);
    }

    [Fact]
    public void Fields_WhenNothingLiesOutsideThem_FillTheAxes()
    {
        var plot = new Plot();
        plot.SlopeField((x, y) => 0, (0, 17), (0, 13));

        // the first arrow is half a cell from the corner
        var (left, top, right, bottom) = new SvgFigure(plot.ToSvg()).Frame;
        var (start, tip) = Arrows(plot)[0];
        Assert.Equal(left + (right - left) / 34, (start.X + tip.X) / 2, tolerance: 0.02);
        Assert.Equal(bottom - (bottom - top) / 26, tip.Y, tolerance: 0.02);
    }

    [Fact]
    public void Fields_WhenAnArgumentIsWrong_ThrowNamingIt()
    {
        var plot = new Plot();

        Assert.Throws<ArgumentNullException>("f", () => plot.VectorField(null!, (0, 1), (0, 1)));
        Assert.Throws<ArgumentNullException>("f", () => plot.SlopeField(null!, (0, 1), (0, 1)));
        Assert.Throws<ArgumentException>("x", () => plot.SlopeField((x, y) => 1, (1, 1), (0, 1)));
        Assert.Throws<ArgumentException>("y", () => plot.VectorField((x, y) => (1, 1), (0, 1), (0, double.NaN)));
        Assert.Empty(plot.Marks);
    }

    /// <summary>17 units by 13 at 10 pixels each, so that every arrow has a cell of 10 by 10 pixels.</summary>
    private static Plot GridPlot() => new() { Axes = false, XLimits = (0, 17), YLimits = (0, 13) };

    /// <summary>Reads the first field back, column by column from the left, and upwards in each.</summary>
    private static ((double X, double Y) Start, (double X, double Y) Tip)[] Arrows(Plot plot)
    {
        var figure = new SvgFigure(plot.ToSvg(plot.Axes ? 800 : 170, plot.Axes ? 450 : 130));
        var lines = figure.Shapes("path").Single(path => (string?)path.Attribute("stroke-width") == "1.5");

        // the path of heads comes straight after the path of lines, and each head starts at its tip
        var heads = figure.Shapes("path").SkipWhile(path => path != lines).ElementAt(1);

        return [.. Points(lines, perArrow: 2).Zip(Points(heads, perArrow: 3))];

        static IEnumerable<(double X, double Y)> Points(XElement path, int perArrow) =>
            SvgFigure.PathNumbers(path).Chunk(2 * perArrow).Select(numbers => (numbers[0], numbers[1]));
    }

    private static double Length(((double X, double Y) Start, (double X, double Y) Tip) arrow) =>
        double.Hypot(arrow.Tip.X - arrow.Start.X, arrow.Tip.Y - arrow.Start.Y);
}
