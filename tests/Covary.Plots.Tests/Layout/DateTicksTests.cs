using System.Globalization;
using Covary.Plots.Layout;

namespace Covary.Plots.Tests.Layout;

public class DateTicksTests
{
    // a slash stands before the group that is written in the second row
    [Theory]
    [InlineData("2024-03-01T09:30:05.2", "2024-03-01T09:30:05.6", "09:30:05.20/1 Mar 2024 09:30:05.25 " +
        "09:30:05.30 09:30:05.35 09:30:05.40 09:30:05.45 09:30:05.50 09:30:05.55 09:30:05.60")]
    [InlineData("2024-03-01T09:30:05.2", "2024-03-01T09:30:05.208", "09:30:05.200/1 Mar 2024 09:30:05.201 " +
        "09:30:05.202 09:30:05.203 09:30:05.204 09:30:05.205 09:30:05.206 09:30:05.207 09:30:05.208")]
    [InlineData("2024-03-01T09:30:05.8", "2024-03-01T09:30:06.1",
        "09:30:05.80/1 Mar 2024 09:30:05.85 09:30:05.90 09:30:05.95 09:30:06.00 09:30:06.05 09:30:06.10")]
    [InlineData("2024-03-01T21:30:05.5", "2024-03-01T21:30:06.1",
        "21:30:05.5/1 Mar 2024 21:30:05.6 21:30:05.7 21:30:05.8 21:30:05.9 21:30:06.0 21:30:06.1")]
    [InlineData("2023-12-31T23:59:55", "2024-01-01T00:00:05",
        "23:59:56/31 Dec 2023 23:59:58 00:00:00/1 Jan 2024 00:00:02 00:00:04")]
    [InlineData("2024-03-01T12:40", "2024-03-01T14:00",
        "12:40/1 Mar 2024 12:50 13:00 13:10 13:20 13:30 13:40 13:50 14:00")]
    [InlineData("2024-02-28T15:00", "2024-02-29T12:00",
        "15:00/28 Feb 2024 18:00 21:00 00:00/29 Feb 2024 03:00 06:00 09:00 12:00")]
    [InlineData("2024-02-26", "2024-03-02", "00:00/26 Feb 2024 12:00 00:00/27 Feb 2024 12:00 00:00/28 Feb 2024 12:00 " +
        "00:00/29 Feb 2024 12:00 00:00/1 Mar 2024 12:00", 1)]
    [InlineData("2024-02-25", "2024-03-02", "25/Feb 2024 26 27 28 29 1/Mar 2024 2")]
    [InlineData("2023-02-25", "2023-03-03", "25/Feb 2023 26 27 28 1/Mar 2023 2 3")]
    [InlineData("2023-12-17", "2024-01-16", "18/Dec 2023 25 1/Jan 2024 8 15")]
    [InlineData("2023-09-01", "2024-02-28", "Sep/2023 Oct Nov Dec Jan/2024 Feb")]
    [InlineData("2023-12-01", "2024-12-01", "Dec/2023 Jan/2024 Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec")]
    [InlineData("2023-11-05", "2025-01-05", "Jan/2024 Apr Jul Oct Jan/2025")]
    [InlineData("2020-03-01", "2022-03-01", "Apr/2020 Jul Oct Jan/2021 Apr Jul Oct Jan/2022")]
    [InlineData("1994-06-01", "2024-06-01", "1995 2000 2005 2010 2015 2020")]
    [InlineData("1624-01-01", "2024-01-01", "1650 1700 1750 1800 1850 1900 1950 2000")]
    [InlineData("0800-01-01", "0840-01-01", "800 805 810 815 820 825 830 835 840")]
    public void Between_WhenGivenTwoDates_MarksTheOnesAPersonWouldChoose(
        string from,
        string to,
        string expected,
        double daysCutOff = 0)
    {
        var ticks = DateTicks.Between(new AxisRange(At(from), At(to) - daysCutOff / 1000));

        var groups = DateTicks.WithNewGroup(ticks);
        var texts = ticks.Select(tick => groups.Contains(tick) ? $"{tick.Label}/{tick.Group}" : tick.Label);
        Assert.Equal(expected, string.Join(" ", texts));
    }

    [Fact]
    public void Between_WhenAWeekOrTwoApart_MarksMondays()
    {
        var weeks = DateTicks.Between(new AxisRange(At("2023-11-20"), At("2024-01-14")));
        var fortnights = DateTicks.Between(new AxisRange(At("2023-11-20"), At("2024-02-28")));

        Assert.Equal(8, weeks.Length);
        Assert.Equal(7, fortnights.Length);
        Assert.All(
            weeks.Concat(fortnights),
            tick => Assert.Equal(DayOfWeek.Monday, DateScale.DateAt(tick.Value).DayOfWeek));
    }

    [Fact]
    public void Between_WhenTheNamesOfMonthsWouldTouch_TakesALongerStep()
    {
        // 130 days on 230 pixels: every second Monday is 25 pixels apart, enough for the days 1 to 31
        // two of those are 50 apart, and Jan 2024 needs 58
        var ticks = DateTicks.Between(new AxisRange(At("2024-01-01"), At("2024-05-10")), width: 230);

        Assert.Equal(["Jan", "Feb", "Mar", "Apr", "May"], ticks.Select(tick => tick.Label));
    }

    [Fact]
    public void Between_WhenRangesAndWidthsAreRandom_MarksSeveralRoundDatesThatFit()
    {
        var random = new Random(8);
        for (var i = 0; i < 2000; i++)
        {
            // from 0.1 seconds to about 1,000 years, on an axis of 230 to 1,200 pixels
            var length = Math.Pow(10, 11.5 * random.NextDouble() - 6);
            var start = 1.5e6 * random.NextDouble() + 1;
            var width = 230 + 970 * random.NextDouble();
            var range = new AxisRange(start, start + length);

            var ticks = DateTicks.Between(range, width);

            Assert.InRange(ticks.Length, 2, 13);
            Assert.All(ticks, tick => Assert.InRange(tick.Value, range.Min - 1e-8, range.Max + 1e-8));

            // the first group is left out later if it is too close to the second
            AssertApart(ticks, PlotLayout.WidestLabel(ticks) / width * length);
            AssertApart([.. DateTicks.WithNewGroup(ticks).Skip(1)], PlotLayout.WidestGroup(ticks) / width * length);
        }

        static void AssertApart(Tick[] marks, double days) =>
            Assert.All(marks.Zip(marks.Skip(1)), pair => Assert.True(pair.Second.Value - pair.First.Value > days));
    }

    [Fact]
    public void Between_WhenAtTheFirstAndLastDates_StaysInsideThem()
    {
        var ticks = DateTicks.Between(new AxisRange(-1e5, 4e6));

        Assert.Equal(["001", "1000", "2000"], ticks.Take(3).Select(tick => tick.Label));
        Assert.Equal("9000", ticks[^1].Label);
    }

    [Fact]
    public void Between_WhenAShortAxisStartsJustAfterASecond_LeavesThatSecondOut()
    {
        var start = At("2024-03-01T14:00:00.0004");
        var range = new AxisRange(start, start + 8.1 / TimeSpan.MillisecondsPerDay);

        var ticks = DateTicks.Between(range);

        Assert.Equal("14:00:00.001", ticks[0].Label);
        Assert.All(ticks, tick => Assert.InRange(tick.Value, range.Min, range.Max));
    }

    [Fact]
    public void DateAt_WhenGivenDays_ReturnsTheDateToATenthOfAMillisecond()
    {
        var random = new Random(3);
        for (var i = 0; i < 1000; i++)
        {
            // doubles are too far apart for this after about the year 7000
            var date = new DateTime(random.NextInt64(new DateTime(7000, 1, 1).Ticks / 1000) * 1000);

            Assert.Equal(date, DateScale.DateAt(DateScale.Days(date)));
        }

        Assert.Equal(DateTime.MaxValue, DateScale.DateAt(DateScale.Days(DateTime.MaxValue)));
    }

    private static double At(string date) => DateScale.Days(DateTime.Parse(date, CultureInfo.InvariantCulture));
}
