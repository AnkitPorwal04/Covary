namespace Covary.GaussianProcesses.Tests;

public class ConstantMeanTests
{
    [Theory]
    [InlineData(-3.5)]
    [InlineData(0)]
    [InlineData(2)]
    public void At_WhenInputChanges_ReturnsSameConstant(double constant)
    {
        var mean = new ConstantMean(constant);

        Assert.Equal(constant, mean.At([-2]));
        Assert.Equal(constant, mean.At([5]));
    }

    [Fact]
    public void At_WhenPointHasTwoInputs_ReturnsConstant()
    {
        Assert.Equal(2, new ConstantMean(2).At([5, 6]));
    }
}
