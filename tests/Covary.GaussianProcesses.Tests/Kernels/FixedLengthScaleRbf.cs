using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

internal sealed class FixedLengthScaleRbf(double variance) : Kernel
{
    public override int SettingCount => 1;
    public override Vector<double> LogSettings => Vector<double>.From([Math.Log(variance)]);

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2) =>
        variance * Math.Exp(-(x1[0] - x2[0]) * (x1[0] - x2[0]) / 2);

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings) =>
        new FixedLengthScaleRbf(Math.Exp(logSettings[0]));

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination) =>
        destination[0] = Covariance(x1, x2);
}
