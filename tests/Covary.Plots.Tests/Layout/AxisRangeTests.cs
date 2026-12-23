using Covary.Plots.Layout;

namespace Covary.Plots.Tests.Layout;

public class AxisRangeTests
{
    [Theory]
    [InlineData(0, 100, -4, 104)] // 4% of 100
    [InlineData(50, 50, 45, 55)] // no width, so 10% of 50
    [InlineData(-50, -50, -55, -45)]
    [InlineData(0, 0, -1, 1)] // 10% of zero would be no help
    public void Covering_WhenGivenValues_PadsBothEnds(double first, double second, double min, double max)
    {
        var range = AxisRange.Covering([first, second]);

        Assert.Equal(min, range.Min, precision: 12);
        Assert.Equal(max, range.Max, precision: 12);
    }

    [Fact]
    public void Covering_WhenValuesDifferOnlyByRounding_TreatsThemAsConstant()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        var range = AxisRange.Covering([0.3, 0.1 + 0.2]);

        Assert.Equal(0.27, range.Min, precision: 12);
        Assert.Equal(0.33, range.Max, precision: 12);
    }
}
