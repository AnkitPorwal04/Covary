namespace Covary.Plots.Rendering;

/// <summary>The colours of a heat map, from cream through apricot to rust.</summary>
internal static class ColorScale
{
    // equal steps in height should look like equal steps in colour, so each of these is darker than the last by the
    // same amount: their lightness (CIE L*, where white is 100) is 97, 84, 71, 58 and 45
    // lightness alone gives the order, so it survives a grey printer and colour blindness
    // it stops at rust, because a line in ink is hard to see on anything darker
    private static readonly PlotColor[] Stops =
    [
        new(255, 244, 230),
        new(251, 199, 150),
        new(228, 158, 103),
        new(203, 117, 58),
        PlotColor.Rust,
    ];

    /// <summary>The colour at a fraction of the way from the lowest height to the highest.</summary>
    public static PlotColor At(double fraction)
    {
        // 0.6 is 2.4 stops along, so it is 0.4 of the way from stop 2 to stop 3
        var position = fraction * (Stops.Length - 1);
        var i = Math.Min((int)position, Stops.Length - 2);
        var (from, to, t) = (Stops[i], Stops[i + 1], position - i);

        return new PlotColor(Mix(from.R, to.R), Mix(from.G, to.G), Mix(from.B, to.B));

        byte Mix(byte a, byte b) => (byte)Math.Round(double.Lerp(a, b, t));
    }
}
