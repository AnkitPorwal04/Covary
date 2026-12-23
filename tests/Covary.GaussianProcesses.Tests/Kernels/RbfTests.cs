using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class RbfTests
{
    [Theory]
    [InlineData(0, 1.0)]
    [InlineData(1, 0.6065306597126334)]  // exp(-1/2)
    [InlineData(2, 0.1353352832366127)]  // exp(-2)
    public void Covariance_WhenDistanceGrows_ReturnsSmallerValue(double distance, double expected)
    {
        var kernel = new Rbf(lengthScale: 1, variance: 1);

        Assert.Equal(expected, kernel.Covariance(5, 5 + distance), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsAreTheSame_ReturnsVariance()
    {
        var kernel = new Rbf(lengthScale: 2, variance: 4);

        Assert.Equal(4, kernel.Covariance(3, 3), precision: 12);
    }

    [Fact]
    public void Covariance_WhenLengthScaleAndDistanceDouble_ReturnsSameValue()
    {
        var narrow = new Rbf(lengthScale: 1, variance: 1);
        var wide = new Rbf(lengthScale: 2, variance: 1);

        Assert.Equal(narrow.Covariance(0, 1), wide.Covariance(0, 2), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsAreSwapped_ReturnsSameValue()
    {
        var kernel = new Rbf(lengthScale: 1.5, variance: 3);

        Assert.Equal(kernel.Covariance(1, 2.5), kernel.Covariance(2.5, 1), precision: 12);
    }

    [Fact]
    public void Gradient_WhenGivenWorkedExample_ReturnsExpectedGradient()
    {
        var gradient = new Rbf(lengthScale: 2, variance: 1.5).Gradient(4, 1);

        var k = 1.5 * Math.Exp(-9.0 / 8);
        Assert.Equal(2, gradient.Length);
        Assert.Equal(k * 9 / 4, gradient[0], precision: 12);
        Assert.Equal(k, gradient[1], precision: 12);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 0.5)]
    [InlineData(3, 1)]
    [InlineData(-2, 2)]
    public void Gradient_WhenEachSettingIsNudged_ReturnsMatchingGradient(double x1, double x2)
    {
        GradientCheck.MatchesNudges(
            logs => new Rbf(Math.Exp(logs[0]), Math.Exp(logs[1])).Covariance(x1, x2),
            Vector<double>.From([Math.Log(1.7), Math.Log(2.5)]),
            new Rbf(lengthScale: 1.7, variance: 2.5).Gradient(x1, x2));
    }

    [Fact]
    public void Gradient_WhenLengthScaleIsVeryLarge_ReturnsExpectedGradient()
    {
        var gradient = new Rbf(lengthScale: 1e200, variance: 1).Gradient(0, 1e200);

        // z = 1, so both derivatives are exp(-1/2). The squares of the distance and length scale would overflow
        Assert.Equal(Math.Exp(-0.5), gradient[0], precision: 12);
        Assert.Equal(Math.Exp(-0.5), gradient[1], precision: 12);
    }

    [Fact]
    public void LogSettings_WhenGivenSettings_ReturnsTheirLogsInConstructorOrder()
    {
        var logSettings = new Rbf(lengthScale: 2, variance: 3).LogSettings;

        Assert.Equal(2, logSettings.Length);
        Assert.Equal(Math.Log(2), logSettings[0], precision: 12);
        Assert.Equal(Math.Log(3), logSettings[1], precision: 12);
    }

    [Fact]
    public void LogSettings_WhenRead_ReturnsOneValuePerSetting()
    {
        var kernel = new Rbf(lengthScale: 1.5, variance: 2);

        Assert.Equal(kernel.SettingCount, kernel.LogSettings.Length);
        Assert.Equal(kernel.SettingCount, kernel.Gradient(0, 1).Length);
    }

    [Fact]
    public void WithLogSettings_WhenGivenNewLogSettings_ReturnsKernelWithThoseSettings()
    {
        var kernel = new Rbf(lengthScale: 1, variance: 1)
            .WithLogSettings(Vector<double>.From([Math.Log(2), Math.Log(3)]));

        Assert.IsType<Rbf>(kernel);
        Assert.Equal(3 * Math.Exp(-0.5), kernel.Covariance(0, 2), precision: 12);
        Assert.Equal(Math.Log(2), kernel.LogSettings[0], precision: 12);
        Assert.Equal(Math.Log(3), kernel.LogSettings[1], precision: 12);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 0.7)]
    [InlineData(-1, 2.5)]
    public void WithLogSettings_WhenGivenItsOwnLogSettings_ReturnsKernelWithSameCovariance(double x1, double x2)
    {
        var kernel = new Rbf(lengthScale: 1.3, variance: 0.4);

        var rebuilt = kernel.WithLogSettings(kernel.LogSettings);

        Assert.Equal(kernel.Covariance(x1, x2), rebuilt.Covariance(x1, x2), precision: 12);
    }

    [Fact]
    public void WithLogSettings_WhenCalled_LeavesOriginalKernelUnchanged()
    {
        var kernel = new Rbf(lengthScale: 1, variance: 1);

        _ = kernel.WithLogSettings(Vector<double>.From([Math.Log(5), Math.Log(5)]));

        Assert.Equal(Math.Exp(-0.5), kernel.Covariance(0, 1), precision: 12);
    }
}
