using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels.Composition;

public class KernelOnInputsTests
{
    [Fact]
    public void Covariance_WhenOtherInputsChange_OnlyUsesTheChosenInput()
    {
        var periodic = new Periodic(1, 24, 2);
        var kernel = periodic.On(1);

        Assert.Equal(periodic.Covariance(3, 10), kernel.Covariance([0, 3], [0, 10]));
        Assert.Equal(periodic.Covariance(3, 10), kernel.Covariance([-7, 3], [99, 10]));
    }

    [Fact]
    public void WithLogSettings_WhenGivenNewSettings_KeepsTheChosenInput()
    {
        var changed = new Rbf(2, 3);

        var kernel = new Rbf(1, 1).On(1).WithLogSettings(changed.LogSettings);

        Assert.Equal(changed.Covariance(0, 4), kernel.Covariance([9, 0], [5, 4]), precision: 12);
    }

    [Fact]
    public void Covariance_WhenPointDoesNotHaveTheInput_ThrowsArgumentException()
    {
        var kernel = new Rbf(1, 1).On(1);

        Assert.Throws<ArgumentException>(() => kernel.Covariance(1, 2));
        Assert.Throws<ArgumentException>(() => kernel.Covariance([1, 2], [1]));
        Assert.Throws<ArgumentException>(() => kernel.WriteGradient([1], [1], new double[2]));
    }

    [Fact]
    public void Covariance_WhenPointsHaveDifferentLengths_ThrowsArgumentException()
    {
        // both points have the input it uses, but they cannot come from the same table
        var kernel = new Rbf(1, 1).On(0);

        Assert.Throws<ArgumentException>(() => kernel.Covariance([1, 2], [1]));
        Assert.Throws<ArgumentException>(() => kernel.WriteGradient([1], [1, 2], new double[2]));
    }

    [Fact]
    public void On_WhenGivenARange_UsesThoseInputs()
    {
        // a map in km, from the last two columns
        var map = new Rbf([5, 10], 2);

        var expected = map.Covariance([1, 2], [4, 7]);

        Assert.Equal(expected, map.On(1..3).Covariance([99, 1, 2], [-7, 4, 7]));
        Assert.Equal(expected, map.On(1..).Covariance([99, 1, 2], [-7, 4, 7]));
        Assert.Equal(expected, map.On(^2..).Covariance([99, 1, 2], [-7, 4, 7]));
    }

    [Fact]
    public void On_WhenThereIsNothingToChoose_ThrowsArgumentException()
    {
        var kernel = new Rbf(1, 1);

        Assert.Throws<ArgumentOutOfRangeException>("input", () => kernel.On(-1));
        Assert.Throws<ArgumentException>("inputs", () => kernel.On(3..1));
        Assert.Throws<ArgumentException>("inputs", () => kernel.On(1..1));
        Assert.Throws<ArgumentException>("inputs", () => kernel.On(^1..^2));
    }

    [Fact]
    public void Fit_WhenTheChosenInputIsNotThere_SaysWhichOnesAre()
    {
        var x = Matrix<double>.From([[0, 0], [1, 1]]);

        var missing = Assert.Throws<ArgumentException>(
            () => new GaussianProcess(new Rbf(1, 1).On(2), 0.1).Fit(x, [1, 2]));
        var tooMany = Assert.Throws<ArgumentException>(
            () => new GaussianProcess(new Rbf(1, 1).On(0..2), 0.1).Fit(x, [1, 2]));

        var missingRange = Assert.Throws<ArgumentException>(
            () => new GaussianProcess(new Rbf([1, 1], 1).On(1..3), 0.1).Fit(x, [1, 2]));

        Assert.Equal("On chooses input 2, counted from 0, but the points have 2 inputs", missing.Message);
        Assert.Equal("On chooses inputs 1..3, counted from 0, but the points have 2 inputs", missingRange.Message);
        Assert.Contains("The number of inputs for Rbf is 1, but the points have 2", tooMany.Message);
    }
}
