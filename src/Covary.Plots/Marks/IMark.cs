namespace Covary.Plots.Marks;

/// <summary>
/// Anything drawn on a plot. The axes stretch to hold its values. A new mark is a record that implements this, with a
/// case in PlotRenderer that draws it.
/// </summary>
internal interface IMark
{
    IEnumerable<double> DrawnX { get; }

    IEnumerable<double> DrawnY { get; }

    /// <summary>True for a solid area, which should stand on the axis when it reaches down to 0.</summary>
    bool IsFilled { get; }
}
