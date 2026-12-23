using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class LinearTests
{
    [Fact]
    public void Covariance_WhenGivenWorkedExample_AddsTheInterceptAndTheSlope()
    {
        var kernel = new Linear(slopeVariance: 2, interceptVariance: 5, center: 0);

        // 5 + 2 * 3 * 4 = 29, and across 0 the slope pulls the two ends apart: 5 + 2 * -3 * 4 = -19
        Assert.Equal(29, kernel.Covariance(3, 4));
        Assert.Equal(-19, kernel.Covariance(-3, 4));

        // the variance grows with the distance from 0
        Assert.Equal(5, kernel.Covariance(0, 0));
        Assert.Equal(23, kernel.Covariance(3, 3));
    }

    [Theory]
    [InlineData(0, 0.5)]
    [InlineData(3, 1)]
    [InlineData(-2, 2)]
    public void Gradient_WhenEachSettingIsNudged_ReturnsMatchingGradient(double x1, double x2)
    {
        var kernel = new Linear(slopeVariance: 1.7, interceptVariance: 2.5, center: 0.7);

        GradientCheck.MatchesNudges(
            logs => kernel.WithLogSettings(logs).Covariance(x1, x2),
            kernel.LogSettings,
            kernel.Gradient(x1, x2));
    }

    [Fact]
    public void Gradient_WhenGivenWorkedExample_ReturnsEachTerm()
    {
        // the slope's term is 2 * 3 * 4 = 24, and the intercept's is 5
        var gradient = new Linear(slopeVariance: 2, interceptVariance: 5, center: 0).Gradient(3, 4);

        Assert.Equal([24, 5], gradient.ToArray());
    }

    [Fact]
    public void WithLogSettings_WhenGivenItsOwnLogSettings_ReturnsTheSameSettings()
    {
        var kernel = new Linear(slopeVariance: 2, interceptVariance: 3, center: 0);

        var rebuilt = Assert.IsType<Linear>(kernel.WithLogSettings(kernel.LogSettings));

        Assert.Equal([Math.Log(2), Math.Log(3)], kernel.LogSettings.ToArray());
        Assert.Equal(2, rebuilt.SlopeVariance, precision: 14);
        Assert.Equal(3, rebuilt.InterceptVariance, precision: 14);
    }

    [Fact]
    public void Predict_WhenTwoObservationsAreExact_IsTheLineThroughThem()
    {
        // y = 1 + 2 * x goes through (0, 1) and (1, 3), and no other line does, so nothing is uncertain
        var posterior = new GaussianProcess(new Linear(1, 1, center: 0), noiseVariance: 0).Fit([0, 1], [1, 3]);

        Assert.Equal(21, posterior.Predict(10).Mean, precision: 12);
        Assert.Equal(0, posterior.Predict(10).StandardDeviation, precision: 5);
    }

    [Fact]
    public void Predict_WhenThePriorIsWide_AgreesWithLeastSquares()
    {
        // the averages are 1 and 2, and the slope is sum(dx * dy) / sum(dx^2) = 3 / 2, so y = 0.5 + 1.5 * x
        // the variance at x is noise * (1 / n + (x - 1)^2 / sum(dx^2)), so 0.1 * (1 / 3 + 81 / 2) at 10
        var model = new GaussianProcess(new Linear(1e6, 1e6, center: 0), noiseVariance: 0.1);

        var prediction = model.Fit([0, 1, 2], [1, 1, 4]).Predict(10);

        Assert.Equal(15.5, prediction.Mean, tolerance: 1e-4);
        Assert.Equal(0.1 * (1.0 / 3 + 81.0 / 2), prediction.Variance, tolerance: 1e-4);
    }

    [Fact]
    public void Train_WhenXIsInYearsAndCenterIsItsAverage_ContinuesTheTrend()
    {
        // y rises by 0.1 a year, with errors of 0.1 up and down
        // with a center of 0 the forecast is 15.4, give or take 0.1
        double[] x = [.. Enumerable.Range(2000, 24)];
        double[] y = [.. x.Select(t => 14 + 0.1 * (t - 2000) + (t % 2 == 0 ? 0.1 : -0.1))];
        var start = new GaussianProcess(new Linear(0.01, 0.5, center: x.Average()), noiseVariance: 0.05);

        var result = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 100)).Train(x, y, start);

        Assert.Equal(18, result.Posterior.Predict(2040).Mean, tolerance: 0.2);
        Assert.Equal(x.Average(), Assert.IsType<Linear>(result.Model.Kernel).Center);
    }

    [Fact]
    public void Predict_WhenLinesAreMultiplied_FitsAQuadratic()
    {
        var line = new Linear(10, 10, center: 0);
        var model = new GaussianProcess(line * line, noiseVariance: 1e-6);

        var posterior = model.Fit([-1, 0, 1, 2], [3, 1, 1, 3]);

        // y = 1 - x + x^2, so 13 at -3
        Assert.Equal(13, posterior.Predict(-3).Mean, tolerance: 1e-3);
    }

    [Fact]
    public void Train_WhenDataHaveATrend_FindsTheSlopeAndTheNoise()
    {
        // y = 3 + 2 * x, with a fixed pattern of errors of 0.1 up and down
        double[] x = [.. Enumerable.Range(-10, 21)];
        double[] y = [.. x.Select(t => 3 + 2 * t + (t % 2 == 0 ? 0.1 : -0.1))];
        var start = new GaussianProcess(new Linear(1, 10, center: 0), noiseVariance: 1);
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 100));

        var result = trainer.Train(x, y, start);
        var trained = Assert.IsType<Linear>(result.Model.Kernel);

        // the prior means are 0, so the likeliest variance for one slope of 2 is about 2^2, and 3^2 for the intercept
        Assert.True(result.Converged);
        Assert.Equal(4, trained.SlopeVariance, tolerance: 0.01);
        Assert.Equal(9, trained.InterceptVariance, tolerance: 0.05);
        Assert.Equal(0.01, result.Model.NoiseVariance, tolerance: 0.002);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenCenterIsNotFinite_ThrowsNamingIt(double center) =>
        Assert.Throws<ArgumentOutOfRangeException>("center", () => new Linear(1, 1, center));
}
