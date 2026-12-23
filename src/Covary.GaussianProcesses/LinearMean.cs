namespace Covary.GaussianProcesses;

/// <summary>
/// A prior mean that is a straight line, slope * x + intercept, for a curve that varies around a known trend.
/// </summary>
public sealed class LinearMean(double slope, double intercept) : IMeanFunction
{
    public double At(ReadOnlySpan<double> x) => x.Length == 1
        ? (slope * x[0]) + intercept
        : throw new ArgumentException($"LinearMean takes 1 input, but x has {x.Length}", nameof(x));
}
