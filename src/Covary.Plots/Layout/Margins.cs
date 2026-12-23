using static Covary.Plots.Layout.PlotLayout;

namespace Covary.Plots.Layout;

/// <summary>The space around the data for the labels, the title, the legend and the colour key, in pixels.</summary>
internal readonly record struct Margins(double Left, double Top, double Right, double Bottom)
{
    private const double XLabelsHeight = 50;
    private const double YLabelWidth = 26;
    private const double SmallestRightMargin = 20;

    public static Margins Around(Plot plot, FittedAxes axes)
    {
        if (!plot.Axes) return default;

        var left = Math.Max(YLabelWidth + WidestLabel(axes.YTicks) + TickLabelGap, HalfOfXLabel(axes));

        // the legend gets its own strip above the data, where it cannot cover a curve
        var top = TitleHeight + LegendRowHeight * plot.Series.Count(s => s.Label is not null);

        // the colour key stands to the right of the data, with its labels to the right of that
        var hasKey = axes.HeightTicks.Length > 0;
        var key = hasKey ? ColorKeyWidth + TickLabelGap + WidestLabel(axes.HeightTicks) + TickLabelGap : 0;

        return new Margins(left, top, BesideData(axes) + key, XLabelsHeight + GroupsHeight(axes.XTicks));
    }

    /// <summary>The gap to the right of the data, before any colour key.</summary>
    public static double BesideData(FittedAxes axes)
    {
        // x labels are centred on their ticks, so half of the last can hang past the end of the axis
        return Math.Max(SmallestRightMargin, HalfOfXLabel(axes));
    }

    /// <summary>The height of the second row of labels, which only dates have.</summary>
    public static double GroupsHeight(Tick[] xTicks) => xTicks.Any(tick => tick.Group != "") ? 16 : 0;

    private static double HalfOfXLabel(FittedAxes axes) =>
        Math.Max(WidestLabel(axes.XTicks), WidestGroup(axes.XTicks)) / 2;
}
