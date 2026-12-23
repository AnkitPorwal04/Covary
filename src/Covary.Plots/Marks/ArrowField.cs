using Covary.Plots.Layout;

namespace Covary.Plots.Marks;

/// <summary>Arrows over a rectangle, one in the middle of each cell of a coarse grid.</summary>
internal sealed record ArrowField(
    AxisRange X,
    AxisRange Y,
    FieldArrow[] Arrows,
    PlotColor Color,
    bool EqualLengths) : RectangleMark(X, Y)
{
    // enough arrows to follow a curve by eye, and few enough to tell apart on a phone
    // both are odd, so there is a column and a row in the very middle
    public const int Columns = 17;
    public const int Rows = 13;

    public override bool IsFilled => false;
}

/// <summary>The step is in the units of the axes. The field is scaled as a whole before it is drawn.</summary>
internal readonly record struct FieldArrow((double X, double Y) Middle, (double X, double Y) Step);
