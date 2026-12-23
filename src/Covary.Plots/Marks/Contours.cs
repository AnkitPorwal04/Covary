using Covary.Plots.Layout;

namespace Covary.Plots.Marks;

/// <summary>Lines of equal height over a rectangle, like those on a map of hills.</summary>
internal sealed record Contours(AxisRange X, AxisRange Y, ContourLine[] Lines) : RectangleMark(X, Y)
{
    public override bool IsFilled => false;
}

/// <summary>
/// The places with one height, as short straight pieces in no special order. LabelAt is null if every piece is too
/// near the edge to have a label.
/// </summary>
internal sealed record ContourLine(Tick Level, List<ContourPiece> Pieces, (double X, double Y)? LabelAt);

internal readonly record struct ContourPiece((double X, double Y) From, (double X, double Y) To);
