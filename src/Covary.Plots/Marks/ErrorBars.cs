namespace Covary.Plots.Marks;

/// <summary>
/// The bars through points with an interval around them. The points are a Series, which gives them their place in the
/// legend.
/// </summary>
internal sealed record ErrorBars(
    ((double X, double Y) Lower, (double X, double Y) Upper)[] Intervals,
    PlotColor Color,
    bool Horizontal) : IMark
{
    public IEnumerable<double> DrawnX => Intervals.SelectMany(ends => new[] { ends.Lower.X, ends.Upper.X });

    public IEnumerable<double> DrawnY => Intervals.SelectMany(ends => new[] { ends.Lower.Y, ends.Upper.Y });

    public bool IsFilled => false;
}
