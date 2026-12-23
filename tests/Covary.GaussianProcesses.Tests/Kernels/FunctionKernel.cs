using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

/// <summary>Uses any function as the covariance, so it can be one that is not valid.</summary>
internal sealed class FunctionKernel(Func<double, double, double> covariance) : Kernel
{
    public override int SettingCount => 0;
    public override Vector<double> LogSettings => new(0);

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2) =>
        covariance(x1[0], x2[0]);

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings) => this;

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
    }
}
