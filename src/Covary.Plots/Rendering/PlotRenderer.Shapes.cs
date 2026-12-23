using System.Numerics;
using Covary.Plots.Marks;
using static Covary.Plots.Rendering.SvgWriter;

namespace Covary.Plots.Rendering;

internal sealed partial class PlotRenderer
{
    private void DrawShape(Shape shape)
    {
        switch (shape)
        {
            case Segment segment: DrawSegment(segment); break;
            case Arrow arrow: DrawArrow(arrow); break;
            case Polygon polygon: DrawPolygon(polygon); break;
            case Circle circle: DrawCircle(circle); break;
            case Text text: DrawTextInData(text); break;
        }
    }

    private void DrawSegment(Segment segment) =>
        DrawStroke($"M{Point(segment.From)}L{Point(segment.To)}", segment.Color, segment.Width);

    private void DrawArrow(Arrow arrow)
    {
        var start = ToPixels(arrow.From);
        var tip = ToPixels(arrow.To);
        var length = Vector2.Distance(start, tip);
        if (length == 0) return;

        // an arrow shorter than its head is all head
        var (middle, side) = ArrowHead(start, tip, size: Math.Min(1, length / HeadLength));

        // the line stops at the base, or its end would stick out around the tip
        if (length > HeadLength) DrawStroke($"M{Pixel(start)}L{Pixel(middle)}", arrow.Color, width: 3);
        _svg.WriteElement(
            "polygon",
            ("points", $"{Pixel(tip)} {Pixel(middle + side)} {Pixel(middle - side)}"),
            ("fill", arrow.Color.ToString()));
    }

    private void DrawPolygon(Polygon polygon) => _svg.WriteElement(
        "polygon",
        [("points", string.Join(" ", polygon.Points.Select(Point))), .. FillAndOutline(polygon)]);

    private void DrawCircle(Circle circle)
    {
        var middle = ToPixels(circle.Center);
        var topRight = ToPixels(circle.Points[1]);

        // an ellipse has a radius across and another down, for axes with different scales
        _svg.WriteElement(
            "ellipse",
            [
                ("cx", Number(middle.X)),
                ("cy", Number(middle.Y)),
                ("rx", Number(topRight.X - middle.X)),
                ("ry", Number(middle.Y - topRight.Y)),
                .. FillAndOutline(circle),
            ]);
    }

    private void DrawTextInData(Text text)
    {
        // y places the bottom of the letters. A capital is about 0.7 of the font size tall, so move down half of that
        var middle = ToPixels(text.Middle);
        _svg.DrawText(text.Content, middle.X, middle.Y + 0.35 * text.Size, "middle", text.Size, color: text.Color);
    }

    private static (string, string)[] FillAndOutline(Shape shape) =>
    [
        ("fill", shape.Fill?.ToString() ?? "none"),
        ("stroke", shape.Outline?.ToString() ?? "none"),
        ("stroke-width", "2"),
        ("stroke-linejoin", "round"),
    ];

    private string Point((double X, double Y) point) => Point(point.X, point.Y);
}
