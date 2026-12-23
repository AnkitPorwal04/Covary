using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Interpolation;

/// <summary>
/// For curves with a piece of their own in each gap between two points, where gap i is from point i to point i + 1.
/// </summary>
internal static class Gaps
{
    /// <summary>Checks a grid that a surface must go through, with a row for each x and a column for each y.</summary>
    public static void CheckGrid(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Matrix<double> values)
    {
        CheckPlaces(x, nameof(x));
        CheckPlaces(y, nameof(y));
        if (values.Rows != x.Length || values.Columns != y.Length)
            throw new ArgumentException(
                $"Expected {x.Length} rows, one for each x, and {y.Length} columns, one for each y, but got " +
                $"{values.Rows} by {values.Columns}. If each row is for one y, pass values.Transpose()",
                nameof(values));
        MatrixChecks.CheckFinite(values, nameof(values));
    }

    /// <summary>The width of each gap, and the slope of the straight line across it.</summary>
    public static (double[] Width, double[] Slope) Measure(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        var width = new double[x.Length - 1];
        var slope = new double[x.Length - 1];
        for (var i = 0; i < width.Length; i++)
        {
            width[i] = x[i + 1] - x[i];
            slope[i] = (y[i + 1] - y[i]) / width[i];
        }

        return (width, slope);
    }

    /// <summary>The gap that x is in. It throws if x is outside the points.</summary>
    public static int IndexAt(double[] points, double x, string name)
    {
        CheckInside(points, x, name);

        // if x is not one of the points, this is ~(the place of the next one)
        var place = Array.BinarySearch(points, x);
        if (place < 0) return ~place - 1;

        // no gap starts at the last point
        return Math.Min(place, points.Length - 2);
    }

    public static void CheckInside(double[] points, double x, string name)
    {
        if (!(x >= points[0] && x <= points[^1]))
            throw new ArgumentOutOfRangeException(
                name, x, $"{name} must be from {points[0]} to {points[^1]}, where the points are");
    }

    /// <summary>Checks both ends of a range to integrate over.</summary>
    public static void CheckInside(double[] points, (double From, double To) range, string name)
    {
        CheckInside(points, range.From, name);
        CheckInside(points, range.To, name);
    }

    /// <summary>The definite integral of a curve that is at most a cubic in each gap.</summary>
    public static double Area(Func<double, double> curve, double[] points, double from, double to)
    {
        var first = IndexAt(points, from, nameof(from));
        var last = IndexAt(points, to, nameof(to));
        if (to < from) return -Area(curve, points, to, from);

        // Simpson's rule is exact for a cubic: x^3 from 0 to 1 gives (0 + 4 * 1/8 + 1) / 6 = 1/4. So each gap needs
        // only one strip
        var area = 0.0;
        for (var i = first; i <= last; i++)
        {
            var left = Math.Max(from, points[i]);
            var right = Math.Min(to, points[i + 1]);
            area += (right - left) * (curve(left) + 4 * curve((left + right) / 2) + curve(right)) / 6;
        }

        return area;
    }
}
