using Covary.Plots.Layout;

namespace Covary.Plots.Tests.Layout;

public class PlotAreaTests
{
    [Fact]
    public void MapX_WhenValueIsAQuarterAlong_ReturnsAQuarterOfTheWidth()
    {
        var area = new PlotArea(Left: 60, Top: 20, Width: 400, Height: 200, new AxisRange(0, 8), new AxisRange(-2, 2));

        // 60 + 400 * 2/8 = 160
        Assert.Equal(160, area.MapX(2));
    }

    [Fact]
    public void MapY_WhenValueIsHigher_ReturnsASmallerPixel()
    {
        var area = new PlotArea(Left: 60, Top: 20, Width: 400, Height: 200, new AxisRange(0, 8), new AxisRange(-2, 2));

        // 1 is a quarter of the way down from 2 to -2, so 20 + 200 * 1/4 = 70
        Assert.Equal(70, area.MapY(1));
        Assert.Equal(20, area.MapY(2));
        Assert.Equal(220, area.MapY(-2));
    }
}
