namespace Covary.GaussianProcesses.Kernels;

/// <summary>The distance between two points, measured in length scales, of which each input has its own.</summary>
internal sealed class Distance(ReadOnlySpan<double> lengthScales)
{
    public const string WhatToDo =
        "Give it a length scale for each input, as in new Rbf([6, 1000], 50), or choose inputs with On, as in On(0)";

    private readonly double[] _scales = Check(lengthScales);

    public int InputCount => _scales.Length;
    public double[] LengthScales => [.. _scales];
    public IEnumerable<double> Logs => _scales.Select(scale => Math.Log(scale));

    public static double[] ScalesFrom(ReadOnlySpan<double> logs) => [.. logs.ToArray().Select(Math.Exp)];

    public double Between(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        // r = root(sum_i(d_i^2)), where d_i = (x1_i - x2_i) / l_i
        // dividing by l_i puts every input on the same scale, so hours and metres can be added
        var sum = 0.0;
        for (var i = 0; i < _scales.Length; i++)
        {
            var d = (x1[i] - x2[i]) / _scales[i];
            sum += d * d;
        }

        return Math.Sqrt(sum);
    }

    /// <summary>
    /// Writes the derivative for the log of each length scale. It takes the one that a single scale, shared by all the
    /// inputs, would have. r is the distance between the points.
    /// </summary>
    public void WriteGradient(
        double sharedDerivative, double r, ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        // r^2 = sum_i(d_i^2), so 2r * dr = 2 * d_i * d(d_i)
        // let s_i = log l_i, so d(d_i)/ds_i = -d_i, and dr/ds_i = -d_i^2 / r = -r * (d_i^2 / r^2)
        // one shared scale would have dr/ds = -r, so input i gets the share d_i^2 / r^2 of its derivative
        // for one input that is all of it. The longer the scale of an input, the smaller its share, so one that does
        // not matter can fade out
        for (var i = 0; i < _scales.Length; i++)
        {
            var d = (x1[i] - x2[i]) / _scales[i];
            destination[i] = r == 0 ? 0 : sharedDerivative * (d * d / (r * r));
        }
    }

    /// <summary>Returns a copy, so changing the caller's array later does not change the kernel.</summary>
    private static double[] Check(ReadOnlySpan<double> lengthScales)
    {
        if (lengthScales.IsEmpty)
            throw new ArgumentException("At least one length scale is required", nameof(lengthScales));

        return
        [
            .. lengthScales.ToArray()
                .Select((scale, i) => Kernel.CheckSetting(scale, $"{nameof(lengthScales)}[{i}]"))
        ];
    }
}
