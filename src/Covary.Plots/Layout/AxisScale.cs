namespace Covary.Plots.Layout;

/// <summary>
/// How an axis places its values. Each value has a position, and equal steps in position are equally long on the page.
/// </summary>
internal abstract class AxisScale
{
    public static AxisScale Linear { get; } = new LinearScale();

    public static AxisScale Log { get; } = new LogScale();

    public static AxisScale Date { get; } = new DateScale();

    /// <summary>What a value must be, as the end of an error message.</summary>
    public abstract string Allowed { get; }

    /// <summary>False for NaN too.</summary>
    public abstract bool CanHold(double value);

    /// <summary>Minus infinity and infinity are the ends of a line across the whole plot.</summary>
    public abstract double Position(double value);

    /// <summary>The value at a fraction t of the way along the axis, exact at both ends.</summary>
    public abstract double Between(double from, double to, double t);

    /// <summary>The positions that cover every value, with some room at both ends.</summary>
    public abstract AxisRange Covering(IReadOnlyCollection<double> values);

    /// <summary>Chooses the values to mark between two positions.</summary>
    public abstract Tick[] Ticks(AxisRange positions);

    public AxisRange Positions(double min, double max) => new(Position(min), Position(max));
}
