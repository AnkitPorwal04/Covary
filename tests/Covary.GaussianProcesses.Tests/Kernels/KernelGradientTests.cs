using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class KernelGradientTests
{
    public static TheoryData<Kernel> Kernels =>
    [
        new Rbf(1.1, 2),
        new Matern12(0.8, 1.3),
        new Matern32(0.8, 1.3),
        new Matern52(2.1, 0.7),
        new Periodic(1, 2, 3),
        new RationalQuadratic(1, 2, 3),
        new Linear(2, 3, center: 0),
        new Rbf(1.1, 2) + new Matern32(0.8, 1.3) * new Matern52(2.1, 0.7),
        (new Rbf(1.1, 2) + new Matern32(0.8, 1.3)) * new FixedLengthScaleRbf(3)
    ];

    [Theory]
    [MemberData(nameof(Kernels))]
    public void WriteGradient_WhenBufferIsReused_OverwritesOldGradient(Kernel kernel)
    {
        var gradient = new double[kernel.SettingCount];

        // 1e6 is far enough away for the covariance to reach 0
        foreach (var x in new[] { 0.9, 1e6, -0.3 })
        {
            Array.Fill(gradient, double.NaN);

            kernel.WriteGradient([-0.3], [x], gradient);

            Assert.Equal(kernel.Gradient(-0.3, x).AsSpan().ToArray(), gradient);
            Assert.All(gradient, value => Assert.True(double.IsFinite(value)));
        }
    }

    [Theory]
    [MemberData(nameof(Kernels))]
    public void WriteGradient_WhenDestinationHasWrongLength_ThrowsArgumentException(Kernel kernel)
    {
        Assert.Throws<ArgumentException>(() => kernel.WriteGradient([0], [1], new double[kernel.SettingCount - 1]));
        Assert.Throws<ArgumentException>(() => kernel.WriteGradient([0], [1], new double[kernel.SettingCount + 1]));
    }

    public static TheoryData<Kernel> TwoInputKernels =>
    [
        new Rbf([0.8, 2], 1.5),
        new Matern12([0.8, 2], 1.5),
        new Matern32([0.8, 2], 1.5),
        new Matern52([0.8, 2], 1.5),
        new RationalQuadratic([0.8, 2], 0.7, 1.5),
        new Periodic(1, 3, 2).On(1),
        (new Rbf([0.8, 2], 1.5) + new Periodic(1, 3, 2).On(0))
            * new Matern52(2.1, 0.7).On(1)
    ];

    [Theory]
    [MemberData(nameof(TwoInputKernels))]
    public void WriteGradient_WhenPointsHaveTwoInputs_MatchesNudgedSettings(Kernel kernel)
    {
        double[] x1 = [0.4, 1.7];
        double[] x2 = [1.1, -0.6];
        var gradient = new Vector<double>(kernel.SettingCount);

        kernel.WriteGradient(x1, x2, gradient.AsWritableSpan());

        GradientCheck.MatchesNudges(
            logs => kernel.WithLogSettings(logs).Covariance(x1, x2),
            kernel.LogSettings,
            gradient);
    }

    [Theory]
    [MemberData(nameof(TwoInputKernels))]
    public void WriteGradient_WhenPointsHaveTwoInputsAndDestinationHasWrongLength_ThrowsArgumentException(Kernel kernel)
    {
        var tooShort = new double[kernel.SettingCount - 1];
        var tooLong = new double[kernel.SettingCount + 1];

        Assert.Throws<ArgumentException>(() => kernel.WriteGradient([0, 1], [2, 3], tooShort));
        Assert.Throws<ArgumentException>(() => kernel.WriteGradient([0, 1], [2, 3], tooLong));
    }

    [Fact]
    public void WriteGradient_WhenGivenSlice_LeavesSurroundingValuesUnchanged()
    {
        var kernel = (new Rbf(1, 2) + new Matern32(2, 3)) * new FixedLengthScaleRbf(4);
        double[] buffer = [-1, 0, 0, 0, 0, 0, -2];

        kernel.WriteGradient([1], [1], buffer.AsSpan(1, kernel.SettingCount));

        Assert.Equal([-1, 0, 8, 0, 12, 20, -2], buffer);
    }

    [Fact]
    public void Gradient_WhenCompositionHasEighteenSettings_ReturnsEveryGradientInOrder()
    {
        Kernel kernel = new Rbf(1, 1);
        for (var variance = 2; variance <= 9; variance++)
            kernel += new Rbf(1, variance);

        var gradient = kernel.Gradient(0, 0);

        Assert.Equal([0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9], gradient.AsSpan().ToArray());
    }

    [Fact]
    public void Gradient_WhenChildHasNoSettings_OmitsFixedSettings()
    {
        var constant = new ConstantKernel();
        var rbf = new Rbf(1, 3);

        Assert.Equal(0, (constant + constant).Gradient(0, 0).Length);
        Assert.Equal([0, 3], (constant + rbf).Gradient(0, 0).AsSpan().ToArray());
        Assert.Equal([0, 6], (rbf * constant).Gradient(0, 0).AsSpan().ToArray());
        Assert.Equal([0, 6], (constant * rbf).Gradient(0, 0).AsSpan().ToArray());
    }

    private sealed class ConstantKernel : Kernel
    {
        public override int SettingCount => 0;
        public override Vector<double> LogSettings => new(0);
        public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings) => this;
        public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2) => 2;
        public override void WriteGradient(
            ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
        {
        }
    }
}
