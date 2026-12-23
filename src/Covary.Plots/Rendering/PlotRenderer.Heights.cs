using System.Globalization;
using System.Text;
using Covary.Plots.Layout;
using Covary.Plots.Marks;
using static Covary.Plots.Rendering.SvgWriter;
using RectangleF = System.Drawing.RectangleF;

namespace Covary.Plots.Rendering;

// draws heights over two inputs
internal sealed partial class PlotRenderer
{
    private void DrawHeatMap(HeatMap map)
    {
        // measured in cells instead of pixels, a block of cells is only a few whole numbers, which keeps the file small
        // the scale stretches a cell to its size in pixels, and its minus sign makes rows count upwards
        var (left, bottom) = (_area.MapX(map.Grid.X.Min), _area.MapY(map.Grid.Y.Min));
        var cellWidth = (_area.MapX(map.Grid.X.Max) - left) / HeightGrid.Cells;
        var cellHeight = (bottom - _area.MapY(map.Grid.Y.Max)) / HeightGrid.Cells;

        var move = $"translate({Number(left)} {Number(bottom)})";
        _svg.StartElement("g", ("transform", $"{move} scale({Scale(cellWidth)} {Scale(-cellHeight)})"));

        // built up in layers, like a model of a hill: each shade covers every cell that is at least that high
        // painting each cell once would let the page show through as thin lines where two cells meet
        //
        //   layer 2         #
        //   layer 1       # # #
        //   layer 0     # # # # #
        //   shades      0 1 2 1 0
        for (var shade = 0; shade < HeatMap.Shades; shade++)
        {
            var path = Layer(map, shade);
            if (path.Length > 0) _svg.WriteElement("path", ("d", path), ("fill", ShadeColor(shade)));
        }

        _svg.EndElement();

        // a hundredth of a pixel is too coarse here, because an error in the size of one cell grows over 100 of them
        static string Scale(double value) => value.ToString("0.#####", CultureInfo.InvariantCulture);
    }

    /// <summary>Outlines the cells with at least this shade. Neighbours in a row share one block.</summary>
    private static string Layer(HeatMap map, int shade)
    {
        var path = new StringBuilder();
        for (var row = 0; row < HeightGrid.Cells; row++)
        {
            var start = 0;
            for (var column = 0; column <= HeightGrid.Cells; column++)
            {
                // the end of the row closes the last block, just as a lower cell would
                if (column < HeightGrid.Cells && map.Shade(column, row) >= shade) continue;

                if (column > start) path.Append(Block(start, row, column, row + 1));
                start = column + 1;
            }
        }

        return path.ToString();
    }

    private void PlaceContourLabels()
    {
        foreach (var line in _plot.Marks.OfType<Contours>().SelectMany(contours => contours.Lines))
        {
            var label = FindRoomForLabel(line);
            if (!label.IsEmpty) _contourLabels.Add(line, label);
        }
    }

    private void DrawContours(Contours contours)
    {
        foreach (var line in contours.Lines)
        {
            // the line stops on each side of its label, which leaves the number easy to read
            // neighbouring pieces share an end, and their round ends hide the joint
            var hasLabel = _contourLabels.TryGetValue(line, out var label);
            var pieces = line.Pieces
                .Select(piece => (From: ToPixels(piece.From), To: ToPixels(piece.To)))
                .Where(piece => !label.Contains(piece.From.X, piece.From.Y) && !label.Contains(piece.To.X, piece.To.Y));
            var path = string.Concat(pieces.Select(piece => $"M{Pixel(piece.From)}L{Pixel(piece.To)}"));

            DrawStroke(path, PlotColor.Ink, width: 1.25);
            if (hasLabel)
                _svg.DrawText(line.Level.Label, label.X + label.Width / 2, label.Y + label.Height / 2 + 4, "middle");
        }
    }

    /// <summary>The box around a label, or an empty one if it would be cut off or cover another label.</summary>
    private RectangleF FindRoomForLabel(ContourLine line)
    {
        if (line.LabelAt is not { } labelAt) return RectangleF.Empty;

        const float gap = 3;
        var middle = ToPixels(labelAt);
        var box = new RectangleF(middle.X, middle.Y, 0, 0);
        box.Inflate(
            (float)PlotLayout.EstimateWidth(line.Level.Label, PlotLayout.FontSize) / 2 + gap,
            (float)PlotLayout.FontSize / 2 + gap);

        var frame = new RectangleF((float)_area.Left, (float)_area.Top, (float)_area.Width, (float)_area.Height);
        var hasRoom = frame.Contains(box) && !_contourLabels.Values.Any(box.IntersectsWith);

        return hasRoom ? box : RectangleF.Empty;
    }

    private void DrawColorKey(ColorKey key)
    {
        var (area, ticks) = key;

        // in layers too, each from its own height up to the top
        for (var shade = 0; shade < HeatMap.Shades; shade++)
        {
            var bottom = area.Bottom - area.Height * shade / HeatMap.Shades;
            _svg.WriteElement(
                "path",
                ("d", Block(area.Left, area.Top, area.Right, bottom)),
                ("fill", ShadeColor(shade)));
        }

        foreach (var tick in ticks)
        {
            _svg.DrawText(tick.Label, area.Right + PlotLayout.TickLabelGap, area.MapY(tick.Value) + 4, "start");
        }
    }

    private static string ShadeColor(int shade) => ColorScale.At(shade / (HeatMap.Shades - 1.0)).ToString();
}
