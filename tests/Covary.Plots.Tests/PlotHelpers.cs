namespace Covary.Plots.Tests;

internal static class PlotHelpers
{
    /// <summary>A picture from 0 to 10 both ways. Drawn 100 pixels wide, each unit is 10 pixels.</summary>
    public static Plot SquarePlot() => new() { Axes = false, XLimits = (0, 10), YLimits = (0, 10) };

    /// <summary>Checks that adding a mark throws an ArgumentException with a message that starts like this.</summary>
    public static void AssertRejects(string message, Action add) =>
        Assert.StartsWith(message, Assert.Throws<ArgumentException>(add).Message);
}
