using Covary.Plots.Layout;

namespace Covary.Plots.Marks;

/// <summary>A height over a rectangle, drawn as a grid of coloured cells.</summary>
internal sealed record HeatMap(HeightGrid Grid) : RectangleMark(Grid.X, Grid.Y)
{
    /// <summary>With this many, two neighbours are hard to tell apart.</summary>
    public const int Shades = 32;

    /// <summary>The heights from the palest shade to the darkest. A constant height has some room around it.</summary>
    public AxisRange Range { get; } = Grid.Range.IsConstant ? AxisRange.Covering([Grid.Range.Min]) : Grid.Range;

    public override bool IsFilled => true;

    /// <summary>The shade of a cell, from 0 for the lowest heights up to Shades - 1.</summary>
    public int Shade(int column, int row)
    {
        var fraction = (Grid.Middle(column, row) - Range.Min) / Range.Width;

        // the highest point has a fraction of 1, and belongs in the last shade
        return Math.Clamp((int)(Shades * fraction), 0, Shades - 1);
    }
}
