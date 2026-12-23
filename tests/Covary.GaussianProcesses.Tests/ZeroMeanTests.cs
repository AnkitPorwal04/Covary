namespace Covary.GaussianProcesses.Tests;

public class ZeroMeanTests
{
    [Theory]
    [InlineData(-3)]
    [InlineData(0)]
    [InlineData(2.5)]
    public void At_WhenGivenAnyInput_ReturnsZero(double x)
    {
        var mean = new ZeroMean();

        Assert.Equal(0, mean.At([x]));
    }

    [Fact]
    public void At_WhenPointHasTwoInputs_ReturnsZero()
    {
        Assert.Equal(0, new ZeroMean().At([5, 6]));
    }
}
