namespace Covary.Plots.Layout;

/// <summary>
/// A minor tick lies between two powers of ten, and is the first to go when the labels do not fit. A date has a group:
/// the day, month or year that it is in, to write below its label where that changes.
/// </summary>
internal readonly record struct Tick(double Value, string Label, bool IsMinor = false, string Group = "");
