using System.Numerics;
using System.Text;
using Covary.Plots.Marks;
using RectangleF = System.Drawing.RectangleF;

namespace Covary.Plots.Rendering;

internal sealed partial class PlotRenderer
{
    private void DrawArrowField(ArrowField field)
    {
        // one unit of x is this many pixels across, and one unit of y this many up
        var (across, up) = (_area.Width / _area.X.Width, _area.Height / _area.Y.Width);

        // an arrow of length L, with the round end of its line, stays inside a circle of width L + 1.5 around its
        // middle, so if that is less than the shorter side of a cell, no two arrows can touch, whatever their
        // directions
        const double lineWidth = 1.5;
        var cell = Math.Min(across * field.X.Width / ArrowField.Columns, up * field.Y.Width / ArrowField.Rows);
        var room = Math.Max(0, 0.9 * cell - lineWidth);

        var longest = field.Arrows.Select(Length).DefaultIfEmpty().Max();

        var lines = new StringBuilder();
        var heads = new StringBuilder();
        foreach (var arrow in field.Arrows)
        {
            // a step as long as this fills the room
            var full = field.EqualLengths ? Length(arrow) : longest;

            // less than a pixel is too short to show a direction. This leaves out (0, 0) too
            if (room * Length(arrow) <= full) continue;

            var (x, y) = arrow.Middle;
            var (halfX, halfY) = (arrow.Step.X * room / full / 2, arrow.Step.Y * room / full / 2);
            var (start, tip) = (ToPixels((x - halfX, y - halfY)), ToPixels((x + halfX, y + halfY)));

            // the number on a contour line would be hard to read through an arrow
            if (CoversContourLabel(start, tip)) continue;

            // the head is under half the size of the one on a single arrow, and at most 40% of the length
            var size = Math.Min(0.42f, 0.4f * Vector2.Distance(start, tip) / HeadLength);
            var (middle, side) = ArrowHead(start, tip, size);

            lines.Append($"M{Pixel(start)}L{Pixel(middle)}");
            heads.Append($"M{Pixel(tip)}L{Pixel(middle + side)}L{Pixel(middle - side)}Z");
        }

        // two paths hold the whole field, which keeps the file small
        DrawStroke(lines.ToString(), field.Color, lineWidth);
        _svg.WriteElement("path", ("d", heads.ToString()), ("fill", field.Color.ToString()));

        // measured on the page, because that is where the arrows must fit
        double Length(FieldArrow arrow) => double.Hypot(across * arrow.Step.X, up * arrow.Step.Y);
    }

    private bool CoversContourLabel(Vector2 start, Vector2 tip)
    {
        var (topLeft, bottomRight) = (Vector2.Min(start, tip), Vector2.Max(start, tip));
        var box = RectangleF.FromLTRB(topLeft.X, topLeft.Y, bottomRight.X, bottomRight.Y);

        return _contourLabels.Values.Any(box.IntersectsWith);
    }
}
