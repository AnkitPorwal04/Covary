using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class PeriodicTests
{
    [Theory]
    [InlineData(0.5, 0.7461018060799022)] // exp(-2 * sin(pi / 8)^2)
    [InlineData(1, 0.3678794411714424)] // exp(-2 * sin(pi / 4)^2) = exp(-1)
    [InlineData(2, 0.1353352832366127)] // exp(-2 * sin(pi / 2)^2) = exp(-2)
    public void Covariance_WhenDistanceGrows_ReturnsSmallerValue(double distance, double expected)
    {
        var kernel = new Periodic(lengthScale: 1, period: 4, variance: 1);

        Assert.Equal(expected, kernel.Covariance(5, 5 + distance), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsAreTheSame_ReturnsVariance()
    {
        var kernel = new Periodic(lengthScale: 2, period: 3, variance: 4);

        Assert.Equal(4, kernel.Covariance(3, 3), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsAreSwapped_ReturnsSameValue()
    {
        var kernel = new Periodic(lengthScale: 1.5, period: 2, variance: 3);

        Assert.Equal(kernel.Covariance(1, 2.5), kernel.Covariance(2.5, 1), precision: 12);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(-4)]
    [InlineData(20)]
    public void Covariance_WhenShiftedByWholePeriods_ReturnsSameValue(double shift)
    {
        var kernel = new Periodic(lengthScale: 1.5, period: 2, variance: 3);

        Assert.Equal(kernel.Covariance(0, 0.7), kernel.Covariance(0, 0.7 + shift), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointsAreManyPeriodsApart_KeepsItsAccuracy()
    {
        var kernel = new Periodic(lengthScale: 1, period: 24, variance: 1);

        // 6 hours is a quarter of a day, and sin(pi / 4)^2 = 1/2, so covariance = exp(-2 * 1/2)
        // a million days later it is the same time of day, so nothing changes
        Assert.Equal(Math.Exp(-1), kernel.Covariance(5, 11 + 24e6), precision: 14);
    }

    [Fact]
    public void Prior_WhenGridSpansManyPeriods_IsAValidCovariance()
    {
        // a daily cycle, with 200 times spread over 30 years, in hours
        const double Hours = 30 * 365.25 * 24;
        double[] grid = [.. Enumerable.Range(0, 200).Select(i => Hours * i / 199)];
        var kernel = new Periodic(lengthScale: 1, period: 24, variance: 1);

        // throws if the matrix is not positive semidefinite, beyond the rounding expected in a matrix this size
        var prior = new GaussianProcess(kernel, noiseVariance: 0.1).Prior(grid);

        Assert.Equal(200, prior.Mean.Length);
    }

    [Fact]
    public void Gradient_WhenGivenWorkedExample_ReturnsExpectedGradient()
    {
        var gradient = new Periodic(lengthScale: 2, period: 6, variance: 3).Gradient(1, 3);

        // a = pi * 2 / 6 = pi / 3, so sin(a) = sqrt(3) / 2 and cos(a) = 1/2
        // z = sin(a) / 2, so z^2 = 3/16 and k = 3 * exp(-2 * 3/16)
        var k = 3 * Math.Exp(-3.0 / 8);
        Assert.Equal(3, gradient.Length);
        Assert.Equal(k * 3 / 4, gradient[0], precision: 12); // log lengthScale: 4 * z^2 * k
        Assert.Equal(k * Math.Sqrt(3) * Math.PI / 12, gradient[1], precision: 12); // log period: 2 * z * k * a * cos(a)
        Assert.Equal(k, gradient[2], precision: 12); // log variance: k
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 0.5)]
    [InlineData(3, 1)]
    [InlineData(-2, 2)]
    public void Gradient_WhenEachSettingIsNudged_ReturnsMatchingGradient(double x1, double x2)
    {
        var kernel = new Periodic(lengthScale: 1.7, period: 2.3, variance: 2.5);

        GradientCheck.MatchesNudges(
            logs => kernel.WithLogSettings(logs).Covariance(x1, x2),
            kernel.LogSettings,
            kernel.Gradient(x1, x2));
    }

    [Fact]
    public void WriteGradient_WhenCovarianceUnderflows_OverwritesBufferWithZeros()
    {
        var kernel = new Periodic(lengthScale: double.Epsilon, period: 3, variance: 2);
        double[] gradient = [double.NaN, double.NaN, double.NaN];

        kernel.WriteGradient([0], [1], gradient);

        Assert.Equal(0, kernel.Covariance(0, 1));
        Assert.Equal([0, 0, 0], gradient);
    }

    [Fact]
    public void LogSettings_WhenGivenSettings_ReturnsTheirLogsInConstructorOrder()
    {
        var kernel = new Periodic(lengthScale: 2, period: 3, variance: 4);

        Assert.Equal(3, kernel.SettingCount);
        Assert.Equal([Math.Log(2), Math.Log(3), Math.Log(4)], kernel.LogSettings.AsSpan().ToArray());
    }

    [Fact]
    public void WithLogSettings_WhenGivenNewLogSettings_ReturnsNewKernelAndLeavesOriginalUnchanged()
    {
        var kernel = new Periodic(lengthScale: 1, period: 1, variance: 1);

        var updated = kernel.WithLogSettings(Vector<double>.From([Math.Log(2), Math.Log(3), Math.Log(4)]));

        Assert.IsType<Periodic>(updated);
        Assert.Equal(Math.Log(2), updated.LogSettings[0], precision: 12);
        Assert.Equal(Math.Log(3), updated.LogSettings[1], precision: 12);
        Assert.Equal(Math.Log(4), updated.LogSettings[2], precision: 12);
        Assert.Equal([0, 0, 0], kernel.LogSettings.AsSpan().ToArray());
    }
}
