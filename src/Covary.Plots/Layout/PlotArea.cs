namespace Covary.Plots.Layout;

/// <summary>
/// The rectangle of pixels that holds the data, and the map from data to pixels. X and Y are the positions of its
/// edges on the scales.
/// </summary>
internal sealed record PlotArea(double Left, double Top, double Width, double Height, AxisRange X, AxisRange Y)
{
    // Chrome stops drawing some lines that reach beyond about 1e10 pixels, so stop short of that
    // x and y are each pulled in on their own, so a slanted line that ends further away than this changes direction
    private const double FurthestPixel = 1e9;

    public AxisScale XScale { get; init; } = AxisScale.Linear;

    public AxisScale YScale { get; init; } = AxisScale.Linear;

    public double Right => Left + Width;

    public double Bottom => Top + Height;

    public double MapX(double x)
    {
        // fraction = how far x is along the axis, from 0 at X.Min to 1 at X.Max
        // pixel = Left + Width * fraction
        var fraction = (XScale.Position(x) - X.Min) / X.Width;

        return KeepDrawable(Left + Width * fraction);
    }

    public double MapY(double y)
    {
        // SVG measures y downwards from the top of the page, but larger values belong higher up
        // so measure the fraction down from Y.Max instead of up from Y.Min
        var fraction = (Y.Max - YScale.Position(y)) / Y.Width;

        return KeepDrawable(Top + Height * fraction);
    }

    private static double KeepDrawable(double pixel) => Math.Clamp(pixel, -FurthestPixel, FurthestPixel);
}
