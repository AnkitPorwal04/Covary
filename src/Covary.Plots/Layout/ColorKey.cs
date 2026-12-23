namespace Covary.Plots.Layout;

/// <summary>The strip that shows the height of each colour in a heat map. Y holds the heights.</summary>
internal sealed record ColorKey(PlotArea Area, Tick[] Ticks);
