namespace Covary.Plots.Layout;

/// <summary>An axis of dates. The position of a date is the number of days since the start of the year 1.</summary>
internal sealed class DateScale : AxisScale
{
    public override string Allowed => "a date, as Plot.ToX gives it";

    public override bool CanHold(double value) => value >= 0 && value <= Days(DateTime.MaxValue);

    public override double Position(double value) => value;

    public override double Between(double from, double to, double t) => double.Lerp(from, to, t);

    public override AxisRange Covering(IReadOnlyCollection<double> values)
    {
        var ends = Positions(values.Min(), values.Max());

        // a single date has no width, so show a day on each side of it
        return ends.IsConstant ? ends.Widen(1) : AxisRange.Covering([ends.Min, ends.Max]);
    }

    public override Tick[] Ticks(AxisRange positions) => DateTicks.Between(positions);

    public static double Days(DateTime date) => date.Ticks / (double)TimeSpan.TicksPerDay;

    /// <summary>The date at a position, to a tenth of a millisecond, or the nearest that DateTime can hold.</summary>
    public static DateTime DateAt(double days)
    {
        // a double near the year 2000 is up to 5 microseconds from the time it stands for, and rounding removes that
        const long ticksPerStep = TimeSpan.TicksPerMillisecond / 10;
        var steps = (long)Math.Round(Math.Max(days, 0) * (TimeSpan.TicksPerDay / ticksPerStep));

        return new DateTime(Math.Min(steps * ticksPerStep, DateTime.MaxValue.Ticks));
    }
}
