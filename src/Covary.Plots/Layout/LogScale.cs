namespace Covary.Plots.Layout;

/// <summary>
/// The logarithmic axis, where the position of a value is its logarithm to base 10. Each power of ten is equally long.
/// </summary>
internal sealed class LogScale : AxisScale
{
    public override string Allowed => $"above 0 and at most {AxisRange.LargestValue} on a log axis";

    public override bool CanHold(double value) => value > 0 && AxisRange.CanHold(value);

    public override double Position(double value)
    {
        // 0 is infinitely far to the left, and so is the end of a line across the whole plot
        // 13 decimals are far finer than a pixel, and give one position to values that differ only by rounding
        return Math.Round(Math.Log10(Math.Max(value, 0)), 13);
    }

    // log(value) = (1 - t) * log(from) + t * log(to), so half way from 1 to 100 is 10
    public override double Between(double from, double to, double t) => Math.Pow(from, 1 - t) * Math.Pow(to, t);

    public override AxisRange Covering(IReadOnlyCollection<double> values)
    {
        var ends = Positions(values.Min(), values.Max());

        // a single value has no width, so show a power of ten on each side of it
        return ends.IsConstant ? ends.Widen(1) : AxisRange.Covering([ends.Min, ends.Max]);
    }

    public override Tick[] Ticks(AxisRange positions) => TickGenerator.BetweenLogs(positions);
}
