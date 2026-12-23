using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class Matern32Tests : MaternTests
{
    protected override Kernel Create(double lengthScale, double variance) => new Matern32(lengthScale, variance);

    [Theory]
    [InlineData(0.5, 0.7848876539574506)]
    [InlineData(1, 0.4833577245965077)]
    [InlineData(2, 0.13973135019231467)]
    public void Covariance_WhenDistanceGrows_ReturnsSmallerValue(double distance, double expected)
    {
        var kernel = new Matern32(lengthScale: 1, variance: 1);

        // k = (1 + z) * exp(-z), where z = sqrt(3) * distance. At 1 that is 2.732051 * 0.176921 = 0.4834
        Assert.Equal(expected, kernel.Covariance(5, 5 + distance), precision: 12);
    }

    [Fact]
    public void Gradient_WhenGivenWorkedExample_ReturnsExpectedGradient()
    {
        var gradient = new Matern32(lengthScale: 2, variance: 3).Gradient(1, 3);

        // the points are one length scale apart, so z = sqrt(3) and k = 3 * (1 + z) * exp(-z)
        var z = Math.Sqrt(3);
        Assert.Equal(2, gradient.Length);
        Assert.Equal(9 * Math.Exp(-z), gradient[0], precision: 12); // log lengthScale: 3 * z^2 * exp(-z)
        Assert.Equal(3 * (1 + z) * Math.Exp(-z), gradient[1], precision: 12); // log variance: k
    }
}
