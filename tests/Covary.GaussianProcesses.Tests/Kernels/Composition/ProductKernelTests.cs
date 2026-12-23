using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests.Kernels.Composition;

public class ProductKernelTests
{
    [Fact]
    public void Covariance_WhenPointsDiffer_ReturnsProductOfCovariances()
    {
        var kernel = new Rbf(1, 2) * new Matern32(Math.Sqrt(3), 3);

        // the Rbf gives 2 * exp(-1/2). The Matern32 has z = sqrt(3) / sqrt(3) = 1, so it gives 3 * (1 + 1) * exp(-1)
        Assert.Equal(12 * Math.Exp(-1.5), kernel.Covariance(0, 1), precision: 12);
    }

    [Fact]
    public void Gradient_WhenPointsCoincide_ReturnsProductForBothVarianceGradients()
    {
        var kernel = new Rbf(1, 2) * new Matern32(4, 3);

        Assert.Equal([0, 6, 0, 6], kernel.Gradient(1, 1).AsSpan().ToArray());
    }

    [Fact]
    public void Gradient_WhenGivenWorkedExample_ReturnsExpectedGradient()
    {
        var kernel = new Rbf(1, 2) * new Matern32(Math.Sqrt(3), 3);

        var gradient = kernel.Gradient(0, 1);

        // each derivative is multiplied by the other kernel. The Rbf is 2 * exp(-1/2), and so are both its derivatives
        // the Matern32 is 6 * exp(-1), with derivatives 3 * exp(-1) (length scale) and 6 * exp(-1) (variance)
        var product = 12 * Math.Exp(-1.5);
        Assert.Equal(4, gradient.Length);
        Assert.Equal(product, gradient[0], precision: 12);
        Assert.Equal(product, gradient[1], precision: 12);
        Assert.Equal(product / 2, gradient[2], precision: 12);
        Assert.Equal(product, gradient[3], precision: 12);
    }

    [Fact]
    public void Gradient_WhenOneCovarianceUnderflows_ReturnsFiniteZeroGradient()
    {
        var kernel = new Rbf(0.01, 2) * new Matern32(1, 3);

        Assert.Equal([0, 0, 0, 0], kernel.Gradient(0, 1).AsSpan().ToArray());
    }
}
