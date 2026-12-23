using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests.Kernels.Composition;

public class SumKernelTests
{
    [Fact]
    public void Covariance_WhenPointsDiffer_ReturnsSumOfCovariances()
    {
        var kernel = new Rbf(1, 2) + new Matern32(Math.Sqrt(3), 3);

        // the Rbf gives 2 * exp(-1/2). The Matern32 has z = sqrt(3) / sqrt(3) = 1, so it gives 3 * (1 + 1) * exp(-1)
        Assert.Equal(2 * Math.Exp(-0.5) + 6 * Math.Exp(-1), kernel.Covariance(0, 1), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsCoincide_ReturnsSumOfVariances()
    {
        var kernel = new Rbf(1, 2) + new Matern32(4, 3);

        Assert.Equal(5, kernel.Covariance(1, 1), precision: 12);
    }

    [Fact]
    public void Gradient_WhenPointsCoincide_ReturnsSeparateVarianceGradients()
    {
        var kernel = new Rbf(1, 2) + new Matern32(4, 3);

        Assert.Equal([0, 2, 0, 3], kernel.Gradient(1, 1).AsSpan().ToArray());
    }

    [Fact]
    public void Gradient_WhenPointsDiffer_ReturnsLeftGradientThenRightGradient()
    {
        var left = new Rbf(2, 3);
        var right = new Matern32(1, 4);
        var kernel = left + right;

        double[] expected = [.. left.Gradient(-1, 2).AsSpan(), .. right.Gradient(-1, 2).AsSpan()];

        Assert.Equal(expected, kernel.Gradient(-1, 2).AsSpan().ToArray());
    }

    [Fact]
    public void Gradient_WhenEachSettingIsNudged_ReturnsMatchingGradient()
    {
        var kernel = new Rbf(1.1, 2) + new Matern32(0.8, 1.3);

        var gradient = kernel.Gradient(-0.3, 0.9);

        Assert.Equal(4, gradient.Length);
        GradientCheck.MatchesNudges(
            logs => kernel.WithLogSettings(logs).Covariance(-0.3, 0.9),
            kernel.LogSettings,
            gradient);
    }
}
