using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class RationalQuadraticTests
{
    [Theory]
    [InlineData(0.5, 256.0 / 289)] // (17/16)^-2
    [InlineData(1, 0.64)] // (5/4)^-2
    [InlineData(2, 0.25)] // 2^-2
    public void Covariance_WhenDistanceGrows_ReturnsSmallerValue(double distance, double expected)
    {
        var kernel = new RationalQuadratic(lengthScale: 1, alpha: 2, variance: 1);

        // k = (1 + distance^2 / (2 * alpha))^(-alpha) = (1 + distance^2 / 4)^-2
        Assert.Equal(expected, kernel.Covariance(5, 5 + distance), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsAreTheSame_ReturnsVariance()
    {
        var kernel = new RationalQuadratic(lengthScale: 2, alpha: 3, variance: 4);

        Assert.Equal(4, kernel.Covariance(3, 3), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsAreSwapped_ReturnsSameValue()
    {
        var kernel = new RationalQuadratic(lengthScale: 1.5, alpha: 2, variance: 3);

        Assert.Equal(kernel.Covariance(1, 2.5), kernel.Covariance(2.5, 1), precision: 12);
    }

    [Fact]
    public void Covariance_WhenLengthScaleAndDistanceDouble_ReturnsSameValue()
    {
        var narrow = new RationalQuadratic(lengthScale: 1, alpha: 2, variance: 1);
        var wide = new RationalQuadratic(lengthScale: 2, alpha: 2, variance: 1);

        Assert.Equal(narrow.Covariance(0, 1), wide.Covariance(0, 2), precision: 12);
    }

    [Fact]
    public void Covariance_WhenAlphaIsLarge_ApproachesRbf()
    {
        var kernel = new RationalQuadratic(lengthScale: 1.5, alpha: 1e6, variance: 2);
        var rbf = new Rbf(lengthScale: 1.5, variance: 2);

        Assert.Equal(rbf.Covariance(0, 1), kernel.Covariance(0, 1), precision: 6);
    }

    [Theory]
    [InlineData(400, 0.60672007231057135)]
    [InlineData(1e6, 0.60653073552894532)]
    [InlineData(1e13, 0.60653065971264097)]
    [InlineData(1e16, 0.60653065971263342)]
    [InlineData(1e100, 0.60653065971263342)] // exp(-1/2), the same as the RBF
    [InlineData(1e308, 0.60653065971263342)] // twice this is too large for a double
    public void Covariance_WhenAlphaIsLarge_MatchesHighPrecisionValue(double alpha, double expected)
    {
        var kernel = new RationalQuadratic(lengthScale: 1, alpha, variance: 1);

        // (1 + 1 / (2 * alpha))^(-alpha), worked out with 250 digits
        Assert.Equal(expected, kernel.Covariance(0, 1), precision: 14);
        var gradient = kernel.Gradient(0, 1);
        Assert.Equal(expected / (1 + 0.5 / alpha), gradient[0], precision: 14); // log lengthScale: k / (1 + z) here
        Assert.Equal(expected, gradient[2], precision: 14);
    }

    [Fact]
    public void Gradient_WhenGivenWorkedExample_ReturnsExpectedGradient()
    {
        var gradient = new RationalQuadratic(lengthScale: 2, alpha: 5, variance: 3).Gradient(1, 3);

        // z = 2^2 / (2 * 5 * 2^2) = 0.1, so k = 3 * 1.1^-5 and w = z / (1 + z) = 1/11
        var w = 1.0 / 11;
        var k = 3 * Math.Pow(1.1, -5);
        Assert.Equal(3, gradient.Length);
        Assert.Equal(10 * k * w, gradient[0], precision: 12); // log lengthScale: 2 * 5 * k * w
        Assert.Equal(5 * k * (w - Math.Log(1.1)), gradient[1], precision: 12); // log alpha: 5 * k * (w - log(1 + z))
        Assert.Equal(k, gradient[2], precision: 12); // log variance: k
    }

    [Theory]
    [InlineData(400, -1.8928446634271519e-4)]
    [InlineData(600, -1.2624656902911067e-4)]
    [InlineData(1e6, -7.5816291396918639e-8)]
    [InlineData(1e9, -7.5816332423012002e-11)]
    [InlineData(1e16, -7.5816332464079181e-18)]
    [InlineData(1e170, -7.5816332464079178e-172)]
    public void Gradient_WhenAlphaIsLarge_MatchesHighPrecisionAlphaGradient(double alpha, double expected)
    {
        var gradient = new RationalQuadratic(lengthScale: 1, alpha, variance: 1).Gradient(0, 1);

        // alpha * k * (w - log(1 + z)), where z = 1 / (2 * alpha) and w = z / (1 + z), worked out with 60 digits
        Assert.Equal(1, gradient[1] / expected, precision: 11);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 0.5)]
    [InlineData(3, 1)]
    [InlineData(-2, 2)]
    public void Gradient_WhenEachSettingIsNudged_ReturnsMatchingGradient(double x1, double x2)
    {
        var kernel = new RationalQuadratic(lengthScale: 1.7, alpha: 2.3, variance: 2.5);

        GradientCheck.MatchesNudges(
            logs => kernel.WithLogSettings(logs).Covariance(x1, x2),
            kernel.LogSettings,
            kernel.Gradient(x1, x2));
    }

    [Fact]
    public void WriteGradient_WhenCovarianceUnderflows_OverwritesBufferWithZeros()
    {
        var kernel = new RationalQuadratic(lengthScale: double.Epsilon, alpha: 3, variance: 2);
        double[] gradient = [double.NaN, double.NaN, double.NaN];

        kernel.WriteGradient([0], [1], gradient);

        Assert.Equal(0, kernel.Covariance(0, 1));
        Assert.Equal([0, 0, 0], gradient);
    }

    [Fact]
    public void LogSettings_WhenGivenSettings_ReturnsTheirLogsInConstructorOrder()
    {
        var kernel = new RationalQuadratic(lengthScale: 2, alpha: 3, variance: 4);

        Assert.Equal(3, kernel.SettingCount);
        Assert.Equal([Math.Log(2), Math.Log(3), Math.Log(4)], kernel.LogSettings.AsSpan().ToArray());
    }

    [Fact]
    public void WithLogSettings_WhenGivenNewLogSettings_ReturnsNewKernelAndLeavesOriginalUnchanged()
    {
        var kernel = new RationalQuadratic(lengthScale: 1, alpha: 1, variance: 1);

        var updated = kernel.WithLogSettings(Vector<double>.From([Math.Log(2), Math.Log(3), Math.Log(4)]));

        Assert.IsType<RationalQuadratic>(updated);
        Assert.Equal(Math.Log(2), updated.LogSettings[0], precision: 12);
        Assert.Equal(Math.Log(3), updated.LogSettings[1], precision: 12);
        Assert.Equal(Math.Log(4), updated.LogSettings[2], precision: 12);
        Assert.Equal([0, 0, 0], kernel.LogSettings.AsSpan().ToArray());
    }
}
