namespace Covary.GaussianProcesses.Tests;

public class LinearMeanTests
{
    [Theory]
    [InlineData(2, 3, 0, 3)]
    [InlineData(2, 3, -2, -1)]
    [InlineData(-0.5, 1, 3, -0.5)]
    [InlineData(0, -4, 8, -4)]
    public void At_WhenGivenSlopeAndIntercept_ReturnsValueOnLine(
        double slope,
        double intercept,
        double x,
        double expected)
    {
        var mean = new LinearMean(slope, intercept);

        Assert.Equal(expected, mean.At([x]));
    }

    [Fact]
    public void At_WhenPointHasTwoInputs_ThrowsNamingTheMean()
    {
        var mean = new LinearMean(2, 3);

        var exception = Assert.Throws<ArgumentException>(() => mean.At([5, 6]));

        Assert.Equal(13, mean.At([5]));
        Assert.Equal("LinearMean takes 1 input, but x has 2 (Parameter 'x')", exception.Message);
    }
}
