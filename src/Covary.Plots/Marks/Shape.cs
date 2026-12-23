namespace Covary.Plots.Marks;

/// <summary>A shape placed by its points. One with no fill and no outline is given an outline.</summary>
internal abstract record Shape((double X, double Y)[] Points, PlotColor? Fill, PlotColor? Outline) : IMark
{
    public PlotColor? Outline { get; } = Outline ?? (Fill is null ? PlotColor.Ink : null);

    public IEnumerable<double> DrawnX => Points.Select(point => point.X);

    public IEnumerable<double> DrawnY => Points.Select(point => point.Y);

    public bool IsFilled => Fill is not null;
}

internal sealed record Segment((double X, double Y) From, (double X, double Y) To, PlotColor Color, double Width)
    : Shape([From, To], null, Color);

internal sealed record Arrow((double X, double Y) From, (double X, double Y) To, PlotColor Color)
    : Shape([From, To], null, Color);

internal sealed record Polygon((double X, double Y)[] Points, PlotColor? Fill, PlotColor? Outline)
    : Shape(Points, Fill, Outline);

/// <summary>Its points are the lowest and highest corners of the square around it.</summary>
internal sealed record Circle((double X, double Y) Center, double Radius, PlotColor? Fill, PlotColor? Outline)
    : Shape([(Center.X - Radius, Center.Y - Radius), (Center.X + Radius, Center.Y + Radius)], Fill, Outline);

internal sealed record Text((double X, double Y) Middle, string Content, PlotColor Color, double Size)
    : Shape([Middle], null, Color);
