using Covary.Plots.Layout;

namespace Covary.Plots.Tests.Layout;

public class LogScaleTests
{
    [Theory]
    [InlineData(1, 0)]
    [InlineData(1000, 3)]
    [InlineData(1e-100, -100)]
    [InlineData(2, 0.3010299956640)] // from a table of logarithms, to 13 decimals
    [InlineData(0, double.NegativeInfinity)]
    [InlineData(double.NegativeInfinity, double.NegativeInfinity)]
    [InlineData(double.PositiveInfinity, double.PositiveInfinity)]
    public void Position_WhenGivenAValue_ReturnsItsLogarithmToBaseTen(double value, double position) =>
        Assert.Equal(position, AxisScale.Log.Position(value));

    [Fact]
    public void Between_WhenHalfWay_ReturnsTheGeometricMean()
    {
        Assert.Equal(10, AxisScale.Log.Between(1, 100, 0.5), precision: 12);
        Assert.Equal(6, AxisScale.Log.Between(4, 9, 0.5), precision: 12);
    }

    [Fact]
    public void Between_WhenAtTheEnds_IsExactAndNeverOutside()
    {
        var random = new Random(5);
        for (var i = 0; i < 1000; i++)
        {
            var from = Math.Pow(10, 200 * random.NextDouble() - 100);
            var to = from * (1 + 1000 * random.NextDouble());

            Assert.Equal(from, AxisScale.Log.Between(from, to, 0));
            Assert.Equal(to, AxisScale.Log.Between(from, to, 1));
            Assert.InRange(AxisScale.Log.Between(from, to, 1 / 256.0), from, to);
            Assert.InRange(AxisScale.Log.Between(from, to, 255 / 256.0), from, to);
        }
    }

    [Theory]
    [InlineData(1, 100, -0.08, 2.08)] // 4% of two powers of ten
    [InlineData(1e-9, 1e-9, -10, -8)] // one power of ten on each side, whatever the units
    [InlineData(1, 1, -1, 1)]
    [InlineData(1, 1 + 2e-16, -1, 1)] // a difference that is only rounding
    public void Covering_WhenGivenValues_LeavesRoomAtBothEnds(double first, double second, double min, double max)
    {
        var range = AxisScale.Log.Covering([first, second]);

        Assert.Equal(min, range.Min, precision: 12);
        Assert.Equal(max, range.Max, precision: 12);
    }
}
