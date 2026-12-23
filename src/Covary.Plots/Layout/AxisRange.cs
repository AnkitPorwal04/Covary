namespace Covary.Plots.Layout;

/// <summary>The values from one end of an axis to the other.</summary>
internal readonly record struct AxisRange(double Min, double Max)
{
    /// <summary>Doubles end near 1.8e308. Stopping well short keeps the distance between two values finite.</summary>
    public const double LargestValue = 1e300;

    // smaller than this counts as zero. Doubles lose their digits below 1e-308, and a tick step needs some to spare
    private const double SmallestSize = 1e-280;

    private const double Padding = 0.04;

    public double Width => Max - Min;

    /// <summary>The distance from zero to the furthest end.</summary>
    public double Size => Math.Max(Math.Abs(Min), Math.Abs(Max));

    /// <summary>True when Max is no higher than Min, or only by about as much as rounding error would leave.</summary>
    public bool IsConstant
    {
        get
        {
            // a double keeps about 16 digits, and rounding in the caller's own sums can change the last few
            // at 1e-13 of the size, neighbouring ticks still differ within the first 15 digits
            return Width <= 1e-13 * Size || Size < SmallestSize;
        }
    }

    /// <summary>False for NaN too, because every comparison with NaN is false.</summary>
    public static bool CanHold(double value) => Math.Abs(value) <= LargestValue;

    /// <summary>Covers every value, with some room at both ends.</summary>
    public static AxisRange Covering(IReadOnlyCollection<double> values)
    {
        var range = new AxisRange(values.Min(), values.Max());

        // without padding, the frame would cut the first and last points in half
        if (!range.IsConstant) return range.Widen(Padding * range.Width);

        // 4% of no width is still no width, and the coordinate map divides by it
        // so use 10% of the value, which keeps the labels near it. 10% of zero is zero, so use 1 there
        return range.Widen(range.Size < SmallestSize ? 1 : 0.1 * range.Size);
    }

    public AxisRange Widen(double amount) => new(Min - amount, Max + amount);
}
