using Covary.Plots.Layout;
using static Covary.Plots.PlotChecks;

namespace Covary.Plots.Marks;

/// <summary>
/// A function of x and y, sampled over a rectangle that is divided into cells. There is a height at each corner of a
/// cell, so Heights[2, 5] is 2 cells along x and 5 cells up y.
/// </summary>
internal sealed class HeightGrid
{
    /// <summary>The cells along each side. On a figure of the default size, one is about 7 pixels by 4.</summary>
    public const int Cells = 100;

    private readonly AxisScale _xScale;
    private readonly AxisScale _yScale;

    public HeightGrid(Func<double, double, double> f, AxisRange x, AxisRange y, AxisScale xScale, AxisScale yScale)
    {
        X = x;
        Y = y;
        _xScale = xScale;
        _yScale = yScale;

        // 100 cells in a row have 101 corners
        Heights = new double[Cells + 1, Cells + 1];
        for (var column = 0; column <= Cells; column++)
        {
            for (var row = 0; row <= Cells; row++)
            {
                var height = f(XAt(column), YAt(row));
                if (!AxisRange.CanHold(height))
                    throw OutOfRange(height, $"f({XAt(column)}, {YAt(row)})", nameof(f), AxisScale.Linear);

                Heights[column, row] = height;
            }
        }

        Range = new AxisRange(Heights.Cast<double>().Min(), Heights.Cast<double>().Max());
    }

    public AxisRange X { get; }

    public AxisRange Y { get; }

    public double[,] Heights { get; }

    /// <summary>The lowest height and the highest.</summary>
    public AxisRange Range { get; }

    /// <summary>The height in the middle of a cell, taken as the mean of its four corners.</summary>
    public double Middle(int column, int row) =>
        (Heights[column, row] + Heights[column + 1, row] + Heights[column, row + 1] + Heights[column + 1, row + 1]) / 4;

    /// <summary>How far the ground rises over the width of one cell, in the steepest direction.</summary>
    public double Slope(int column, int row)
    {
        var (lowerLeft, lowerRight) = (Heights[column, row], Heights[column + 1, row]);
        var (upperLeft, upperRight) = (Heights[column, row + 1], Heights[column + 1, row + 1]);

        // the rise along each direction is the mean of the rises along two opposite edges
        var alongX = (lowerRight - lowerLeft + upperRight - upperLeft) / 2;
        var alongY = (upperLeft - lowerLeft + upperRight - lowerRight) / 2;

        return double.Hypot(alongX, alongY);
    }

    public (double X, double Y, double Height) Corner(int column, int row) =>
        (XAt(column), YAt(row), Heights[column, row]);

    private double XAt(int column) => _xScale.Between(X.Min, X.Max, column / (double)Cells);

    private double YAt(int row) => _yScale.Between(Y.Min, Y.Max, row / (double)Cells);
}
