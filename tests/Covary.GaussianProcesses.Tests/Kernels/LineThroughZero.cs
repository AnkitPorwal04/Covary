using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

/// <summary>
/// For functions y = slope * x, where the slope has mean 0 and variance 1:
/// covariance = E[slope^2] * x1 * x2 = x1 * x2. It grows without limit, so finite points can overflow it.
/// </summary>
internal sealed class LineThroughZero : Kernel
{
    public override int SettingCount => 0;
    public override Vector<double> LogSettings => new(0);

    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2) => x1[0] * x2[0];

    public override Kernel WithLogSettings(ReadOnlySpan<double> logSettings) => this;

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
    }
}
