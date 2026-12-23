namespace Covary.Plots.Layout;

/// <summary>A plot with its layout, and where its top left corner is in the figure.</summary>
internal sealed record PlacedPlot(Plot Plot, PlotLayout Layout, double Left, double Top);

/// <summary>Divides a figure between rows of plots, so that their frames line up.</summary>
internal static class FigureGrid
{
    /// <summary>The space for the title of the whole figure.</summary>
    public const double FigureTitleHeight = 36;

    private sealed record Cell(Plot Plot, FittedAxes Axes, Margins Margins);

    public static List<PlacedPlot> Place(Figure figure, int width, int height)
    {
        Cell[][] rows =
        [
            .. figure.Rows.Select((row, i) => row.Select((plot, j) => Measure(plot, $"rows[{i}][{j}]")).ToArray())
        ];

        // every plot has the same margins at its sides, the widest that any of them needs
        // so frames in one row are equally wide, and all the rows start and end at the same places
        var left = rows.Max(row => row.Max(cell => cell.Margins.Left));
        var right = rows.Max(row => row.Max(cell => cell.Margins.Right));
        var bottom = rows.Max(row => row.Max(cell => cell.Margins.Bottom));

        // the margin above is shared by one row only, because a long legend should not push all the rows down
        double[] tops = [.. rows.Select(row => row.Max(cell => cell.Margins.Top))];

        var titleHeight = figure.Title is null ? 0 : FigureTitleHeight;
        var frameHeight = (height - titleHeight - tops.Sum()) / rows.Length - bottom;
        CheckRoom(width, height, narrowest: (double)width / rows.Max(row => row.Length) - left - right, frameHeight);

        var placed = new List<PlacedPlot>();
        var y = titleHeight;
        foreach (var (row, top) in rows.Zip(tops))
        {
            var margins = new Margins(left, top, right, bottom);
            var (cellWidth, cellHeight) = ((double)width / row.Length, top + frameHeight + bottom);

            placed.AddRange(row.Select((cell, i) => Place(cell, margins, i * cellWidth, y, cellWidth, cellHeight)));
            y += cellHeight;
        }

        // the titles of the plots have one size, that of the longest
        var titleSize = placed.Min(place => place.Layout.TitleSize);

        return [.. placed.Select(place => place with { Layout = place.Layout with { TitleSize = titleSize } })];
    }

    private static Cell Measure(Plot plot, string name)
    {
        try
        {
            var axes = FittedAxes.Of(plot);

            return new Cell(plot, axes, Margins.Around(plot, axes));
        }
        catch (InvalidOperationException error)
        {
            // an empty plot does not know which one of the figure it is
            throw new InvalidOperationException($"{name}: {error.Message}", error);
        }
    }

    private static void CheckRoom(int width, int height, double narrowest, double lowest)
    {
        if (narrowest < PlotLayout.SmallestSide)
            throw new ArgumentException($"A width of {width} leaves no room for the plots", nameof(width));
        if (lowest < PlotLayout.SmallestSide)
            throw new ArgumentException($"A height of {height} leaves no room for the plots", nameof(height));
    }

    private static PlacedPlot Place(Cell cell, Margins margins, double x, double y, double width, double height)
    {
        if (cell.Plot.Axes)
        {
            var layout = PlotLayout.Create(cell.Plot, cell.Axes, margins, width, height);

            // equal scales can make it smaller than its space, so it goes in the middle, level with its neighbours
            return new PlacedPlot(cell.Plot, layout, x + (width - layout.Width) / 2, y);
        }

        // a plot without axes has nothing to write in the margins, so it goes in the middle of the space of a frame
        var (roomAcross, roomDown) = (width - margins.Left - margins.Right, height - margins.Top - margins.Bottom);
        var drawing = PlotLayout.Create(cell.Plot, cell.Axes, margins, roomAcross, roomDown);

        return new PlacedPlot(
            cell.Plot,
            drawing,
            x + margins.Left + (roomAcross - drawing.Width) / 2,
            y + margins.Top + (roomDown - drawing.Height) / 2);
    }
}
