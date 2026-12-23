using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels.Composition;

public class KernelCompositionTests
{
    [Fact]
    public void LogSettings_WhenKernelsAreNested_ReturnsSettingsFromLeftToRight()
    {
        var left = new Rbf(1, 2);
        var middle = new Matern32(3, 4);
        var right = new Matern52(5, 6);
        var kernel = left + middle * right;

        Assert.Equal(6, kernel.SettingCount);
        Assert.Equal(
            [.. left.LogSettings.AsSpan(), .. middle.LogSettings.AsSpan(), .. right.LogSettings.AsSpan()],
            kernel.LogSettings.AsSpan().ToArray());
    }

    [Theory]
    [InlineData(5)]
    [InlineData(7)]
    public void WithLogSettings_WhenSettingCountIsWrong_ThrowsArgumentException(int count)
    {
        var kernel = (new Rbf(1, 2) + new Matern32(3, 4)) * new Matern52(5, 6);

        Assert.Throws<ArgumentException>(() => kernel.WithLogSettings(new Vector<double>(count)));
    }

    [Fact]
    public void WithLogSettings_WhenKernelIsRepeated_UpdatesEachOccurrenceIndependently()
    {
        var child = new Rbf(1, 1);
        var kernel = child + child;
        var settings = Vector<double>.From([Math.Log(2), Math.Log(3), Math.Log(4), Math.Log(5)]);

        var updated = kernel.WithLogSettings(settings);

        Assert.Equal([0, 0, 0, 0], kernel.LogSettings.AsSpan().ToArray());
        var actual = updated.LogSettings;
        Assert.Equal(settings.Length, actual.Length);
        for (var i = 0; i < settings.Length; i++)
            Assert.Equal(settings[i], actual[i], precision: 12);
    }

    [Fact]
    public void WithLogSettings_WhenLeftKernelIsNested_PreservesGroupingAndSettings()
    {
        var kernel = (new Rbf(1, 1) + new Matern32(1, 1)) * new Matern52(1, 1);
        var a = new Rbf(1, 2);
        var b = new Matern32(3, 4);
        var c = new Matern52(5, 6);

        var updated = kernel.WithLogSettings(
            Vector<double>.From([.. a.LogSettings.AsSpan(), .. b.LogSettings.AsSpan(), .. c.LogSettings.AsSpan()]));

        var expected = (a.Covariance(0, 2) + b.Covariance(0, 2)) * c.Covariance(0, 2);
        Assert.Equal(expected, updated.Covariance(0, 2), precision: 12);
    }

    [Fact]
    public void Covariance_WhenProductIsAdded_EvaluatesProductFirst()
    {
        var kernel = new Rbf(1, 2) + new Matern32(3, 4) * new Matern52(5, 6);

        Assert.Equal(26, kernel.Covariance(1, 1), precision: 12);
    }

    [Fact]
    public void Gradient_WhenEachNestedSettingIsNudged_ReturnsMatchingGradient()
    {
        var kernel = new Rbf(1.1, 2) * (new Matern32(0.8, 1.3) + new Matern52(2.1, 0.7));

        GradientCheck.MatchesNudges(
            logs => kernel.WithLogSettings(logs).Covariance(-0.3, 0.9),
            kernel.LogSettings,
            kernel.Gradient(-0.3, 0.9));
    }

    [Fact]
    public void Evaluate_WhenKernelsAreNested_GradientMatchesKernelAndNoiseGradients()
    {
        var kernel = new Rbf(1.1, 2) + new Matern32(0.8, 1.3) * new Matern52(2.1, 0.7);
        var model = new GaussianProcess(kernel, 0.2);
        var objective = new NegativeLogMarginalLikelihood(model, Matrix<double>.FromColumns([0, 0.5, 2]), [1, -2, 0.5]);

        var gradient = objective.Evaluate(model.LogSettings).Gradient;

        Assert.Equal(7, gradient.Length);
        GradientCheck.MatchesNudges(logs => objective.Evaluate(logs).Value, model.LogSettings, gradient);
    }
}
