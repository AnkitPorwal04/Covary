using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class Matern52Tests : MaternTests
{
    protected override Kernel Create(double lengthScale, double variance) => new Matern52(lengthScale, variance);

    [Theory]
    [InlineData(0.5, 0.8286491424181255)]
    [InlineData(1, 0.5239941088318203)]
    [InlineData(2, 0.13866021913850426)]
    public void Covariance_WhenDistanceGrows_ReturnsSmallerValue(double distance, double expected)
    {
        var kernel = new Matern52(lengthScale: 1, variance: 1);

        // k = (1 + z + z^2 / 3) * exp(-z), where z = sqrt(5) * distance. At 1 that is 4.902735 * 0.106878 = 0.5240
        Assert.Equal(expected, kernel.Covariance(5, 5 + distance), precision: 12);
    }

    [Fact]
    public void Gradient_WhenGivenWorkedExample_ReturnsExpectedGradient()
    {
        var gradient = new Matern52(lengthScale: 2, variance: 3).Gradient(1, 3);

        // the points are one length scale apart, so z = sqrt(5) and k = 3 * (1 + z + 5 / 3) * exp(-z)
        // the derivatives are 3 * z^2 * (1 + z) / 3 * exp(-z) for log lengthScale, and k for log variance
        var z = Math.Sqrt(5);
        Assert.Equal(2, gradient.Length);
        Assert.Equal(5 * (1 + z) * Math.Exp(-z), gradient[0], precision: 12);
        Assert.Equal(3 * (1 + z + 5.0 / 3) * Math.Exp(-z), gradient[1], precision: 12);
    }
}
