using Covary.Plots.Layout;

namespace Covary.Plots;

/// <summary>The checks a plot makes before it adds anything.</summary>
internal static class PlotChecks
{
    public static (double Min, double Max)? CheckLimits(
        (double Min, double Max)? value,
        AxisScale scale,
        string name = "value")
    {
        if (value is var (min, max))
        {
            if (!scale.CanHold(min)) throw OutOfRange(min, "Min", name, scale);
            if (!scale.CanHold(max)) throw OutOfRange(max, "Max", name, scale);
            if (scale.Positions(min, max).IsConstant)
                throw new ArgumentException($"Max is {max}, but must be clearly more than {min}", name);
        }

        return value;
    }

    public static void CheckX(ReadOnlySpan<double> x, AxisScale scale, string name = "x")
    {
        if (x.IsEmpty) throw new ArgumentException("At least one point is required", name);

        CheckValues(x, scale, name);
    }

    public static void CheckIncreasing(ReadOnlySpan<double> x)
    {
        for (var i = 1; i < x.Length; i++)
        {
            if (x[i] <= x[i - 1])
                throw new ArgumentException($"x[{i}] is {x[i]}, but must be more than {x[i - 1]}", nameof(x));
        }
    }

    public static void CheckHeights(ReadOnlySpan<double> heights, AxisScale scale, int count, string name)
    {
        if (heights.Length != count)
            throw new ArgumentException($"Expected {count} values, but got {heights.Length}", name);

        CheckValues(heights, scale, name, allowGaps: true);
    }

    private static void CheckValues(
        ReadOnlySpan<double> values,
        AxisScale scale,
        string name,
        bool allowGaps = false)
    {
        for (var i = 0; i < values.Length; i++)
        {
            var canDraw = allowGaps ? CanDraw(values[i], scale) : scale.CanHold(values[i]);
            if (!canDraw) throw OutOfRange(values[i], $"{name}[{i}]", name, scale);
        }
    }

    /// <summary>NaN is allowed in a height, where it marks a gap.</summary>
    public static bool CanDraw(double height, AxisScale scale) => double.IsNaN(height) || scale.CanHold(height);

    public static ArgumentException OutOfRange(double value, string position, string name, AxisScale scale) =>
        new($"{position} is {value}, but must be {scale.Allowed}", name);
}
