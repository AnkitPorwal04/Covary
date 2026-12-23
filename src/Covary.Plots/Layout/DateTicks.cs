using System.Globalization;
using static Covary.Plots.Layout.PlotLayout;

namespace Covary.Plots.Layout;

/// <summary>Chooses the dates to mark along an axis.</summary>
internal static class DateTicks
{
    // the steps of each unit, the most marks, how to write a date there, and what to write below where that changes
    // a year of months has 13 marks, with the next January. More than 10 of the others are too many to read
    // all but weeks divide the next unit up, so the marks also fall on whole hours, days and years
    // yyyy would write the year 800 as 0800
    private static readonly (Step[] Steps, int Most, string Label, string Group)[] Units =
    [
        ([.. Times(TimeSpan.TicksPerMillisecond, 1, 2, 5)], 10, "HH:mm:ss.fff", "d MMM yyy"),
        ([.. Times(TimeSpan.TicksPerMillisecond, 10, 20, 50)], 10, "HH:mm:ss.ff", "d MMM yyy"),
        ([.. Times(TimeSpan.TicksPerMillisecond, 100, 200, 500)], 10, "HH:mm:ss.f", "d MMM yyy"),
        ([.. Times(TimeSpan.TicksPerSecond, 1, 2, 5, 10, 15, 30)], 10, "HH:mm:ss", "d MMM yyy"),
        ([.. Times(TimeSpan.TicksPerMinute, 1, 2, 5, 10, 15, 30)], 10, "HH:mm", "d MMM yyy"),
        ([.. Times(TimeSpan.TicksPerHour, 1, 2, 3, 6, 12)], 10, "HH:mm", "d MMM yyy"),
        ([.. Times(TimeSpan.TicksPerDay, 1, 2, 7, 14)], 10, "%d", "MMM yyy"),
        ([.. Months(1, 3, 6)], 13, "MMM", "yyy"),
        ([.. Years(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)], 10, "yyy", ""),
    ];

    /// <summary>Gives a date for each whole number, in order, and the number of the last one up to some date.</summary>
    private sealed record Step(Func<long, DateTime> At, Func<DateTime, long> LastUpTo);

    /// <summary>
    /// Marks round dates across the range, with the shortest step whose labels fit in the width in pixels.
    /// </summary>
    public static Tick[] Between(AxisRange days, double width = double.PositiveInfinity)
    {
        var (from, to) = (DateScale.DateAt(days.Min), DateScale.DateAt(days.Max));
        Tick[] ticks = [];

        foreach (var (steps, most, label, group) in Units)
        {
            foreach (var step in steps)
            {
                var first = step.LastUpTo(from);
                if (step.At(first) < from) first++;
                var count = step.LastUpTo(to) - first + 1;
                if (count > most) continue;

                // one mark does not show how long anything is, so shorter steps that are too close are better
                if (count < 2 && ticks.Length > 0) return ticks;

                var dates = Enumerable.Range(0, (int)count).Select(i => step.At(first + i));
                ticks = [.. dates.Select(date =>
                    new Tick(DateScale.Days(date), Write(date, label), Group: Write(date, group)))];
                if (Fit(ticks, width / days.Width)) return ticks;
            }
        }

        return ticks;
    }

    /// <summary>The ticks where a new day, month or year begins, and the first.</summary>
    public static Tick[] WithNewGroup(Tick[] ticks) =>
        [.. ticks.Where((tick, i) => tick.Group != "" && (i == 0 || tick.Group != ticks[i - 1].Group))];

    private static bool Fit(Tick[] ticks, double pixelsPerDay)
    {
        // the group of the first tick can be left out, because the next one shows what came before it
        var groups = WithNewGroup(ticks).Skip(1).ToArray();

        return AreApart(ticks, WidestLabel(ticks)) && AreApart(groups, WidestGroup(ticks));

        bool AreApart(Tick[] marks, double width) =>
            marks.Zip(marks.Skip(1)).All(pair =>
                (pair.Second.Value - pair.First.Value) * pixelsPerDay >= width + TickLabelGap);
    }

    // DateTime starts on a Monday, so every seventh day from there is a Monday too
    private static IEnumerable<Step> Times(long unit, params int[] counts) => counts.Select(count => new Step(
        i => new DateTime(i * count * unit),
        date => date.Ticks / (count * unit)));

    private static IEnumerable<Step> Months(params int[] counts) => counts.Select(count => new Step(
        i => DateTime.MinValue.AddMonths((int)i * count),
        date => ((date.Year - 1) * 12 + date.Month - 1) / count));

    // there is no year 0, so the first of these is the year 1
    private static IEnumerable<Step> Years(params int[] counts) => counts.Select(count => new Step(
        i => new DateTime(Math.Max(1, (int)i * count), 1, 1),
        date => date.Year / count));

    // the invariant culture has English names, and its calendar is the same on every machine
    private static string Write(DateTime date, string format) =>
        format == "" ? "" : date.ToString(format, CultureInfo.InvariantCulture);
}
