using Covary.Plots.Layout;

namespace Covary.Plots.Tests;

public class PlotTextTests
{
    [Fact]
    public void ToSvg_WhenSeriesHaveLabels_PlacesThemInOrderAboveTheData()
    {
        var plot = new Plot();
        plot.FillBetween([0, 1], [0, 0], [1, 1], label: "Band");
        plot.Line([0, 1], [0, 1]);
        plot.Scatter([0, 1], [0, 1], label: "Points");

        var figure = new SvgFigure(plot.ToSvg());
        var band = (double)figure.Text("Band").Attribute("y")!;
        var points = (double)figure.Text("Points").Attribute("y")!;

        // the band itself, then its sample in the legend
        Assert.Equal(2, figure.Bands.Length);

        // the first dots are the data and the last is the sample in the legend
        var highestDot = figure.Shapes("circle").SkipLast(1).Min(dot => (double)dot.Attribute("cy")!);

        Assert.Equal(18, points - band); // the line has no label, so it takes no row
        Assert.True(points < highestDot);
    }

    [Fact]
    public void ToSvg_WhenSeriesHaveLabels_DrawsASampleOfEachBesideItsName()
    {
        var plot = new Plot();
        plot.Scatter([0, 1], [0, 1], "Points", PlotColor.Rust);
        plot.FillBetween([0, 1], [0, 0], [1, 1], "Band", PlotColor.Green);
        plot.Line([0, 1], [0, 1], "Line", PlotColor.Blue);

        // the samples come after the data, so each is the last of its kind
        var figure = new SvgFigure(plot.ToSvg());
        var dot = figure.Shapes("circle").Last();
        var block = figure.Shapes("path").Last(path => path.Attribute("opacity") is not null);
        var line = figure.Shapes("path").Last(path => path.Attribute("stroke-width") is not null);

        Assert.Equal($"{PlotColor.Rust}", (string?)dot.Attribute("fill"));
        Assert.Equal($"{PlotColor.Green}", (string?)block.Attribute("fill"));
        Assert.Equal($"{PlotColor.Blue}", (string?)line.Attribute("stroke"));

        // a band is pale, or it would hide a line that was drawn before it
        Assert.InRange((double)block.Attribute("opacity")!, 0.1, 0.5);

        AssertBeside("Points", (double)dot.Attribute("cy")!);
        AssertBeside("Band", SvgFigure.PathNumbers(block)[1]);
        AssertBeside("Line", SvgFigure.PathNumbers(line)[1]);

        void AssertBeside(string name, double y)
        {
            // letters stand on their y, and reach up by less than the font size
            var foot = (double)figure.Text(name).Attribute("y")!;
            Assert.InRange(y, foot - PlotLayout.FontSize, foot);
        }
    }

    [Fact]
    public void ToSvg_WhenBarsHaveALabel_DrawsASampleBesideIt()
    {
        var plot = new Plot();
        plot.Bars([1, 2], [3, 4], label: "Bars");

        // the two bars, then the sample in the legend
        Assert.Equal(3, new SvgFigure(plot.ToSvg()).Bars.Length);
    }

    [Fact]
    public void ToSvg_WhenAxesHaveLabels_DrawsThem()
    {
        var plot = new Plot { XLabel = "Time", YLabel = "Height" };
        plot.Line([0, 1], [0, 1]);

        var figure = new SvgFigure(plot.ToSvg());

        Assert.NotNull(figure.Text("Time"));
        Assert.StartsWith("rotate(-90 ", (string?)figure.Text("Height").Attribute("transform"));
    }

    [Fact]
    public void ToSvg_WhenTitleContainsMarkup_EscapesIt()
    {
        var plot = new Plot { Title = "</svg> a < b & \"c\"" };
        plot.Line([0, 1], [0, 1]);

        var figure = new SvgFigure(plot.ToSvg());

        Assert.NotNull(figure.Text(plot.Title));
    }

    [Fact]
    public void ToSvg_WhenTextHasInvalidCharacters_ReplacesThem()
    {
        // a control code, a character XML forbids and half of a surrogate pair, then a whole pair, which is valid
        var plot = new Plot { Title = "a\u0001b\uffffc\ud83dd\ud83d\ude00" };
        plot.Line([0, 1], [0, 1]);

        var figure = new SvgFigure(plot.ToSvg());

        Assert.NotNull(figure.Text("a\ufffdb\ufffdc\ufffdd\ud83d\ude00"));
    }

    [Theory]
    [InlineData(10, "16")]
    [InlineData(100, "12.67")] // 760 pixels of room / (0.6 * 100 letters)
    [InlineData(500, "11")]
    public void ToSvg_WhenTitleIsLong_ShrinksItToFit(int length, string expected)
    {
        var plot = new Plot { Title = new string('a', length) };
        plot.Line([0, 1], [0, 1]);

        var title = new SvgFigure(plot.ToSvg()).Text(plot.Title);

        Assert.Equal(expected, (string?)title.Attribute("font-size"));
    }
}
