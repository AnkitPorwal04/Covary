using Covary.Plots.Layout;

namespace Covary.Plots.Marks;

/// <summary>Something drawn from a function of x and y over a rectangle, which it covers from edge to edge.</summary>
internal abstract record RectangleMark(AxisRange X, AxisRange Y) : IMark
{
    public IEnumerable<double> DrawnX => [X.Min, X.Max];

    public IEnumerable<double> DrawnY => [Y.Min, Y.Max];

    public abstract bool IsFilled { get; }
}
