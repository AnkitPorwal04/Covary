using System.Globalization;
using Covary.Plots.Layout;
using Covary.Plots.Marks;
using static Covary.Plots.Tests.PlotHelpers;

namespace Covary.Plots.Tests;

public class PlotDateAxisTests
{
    [Fact]
    public void ToX_WhenGivenADate_CountsDaysFromTheYearOne()
    {
        Assert.Equal(0, Plot.ToX(new DateOnly(1, 1, 1)));
        Assert.Equal(365, Plot.ToX(new DateOnly(2, 1, 1)));

        // 6 in the evening is three quarters of the way through a day, and a leap year has 366
        var start = new DateOnly(2024, 1, 1);
        Assert.Equal(0.75, Plot.ToX(new DateTime(2024, 1, 1, 18, 0, 0)) - Plot.ToX(start));
        Assert.Equal(366, Plot.ToX(new DateOnly(2025, 1, 1)) - Plot.ToX(start));
    }

    [Theory]
    [InlineData(DateTimeKind.Local)]
    [InlineData(DateTimeKind.Utc)]
    public void ToX_WhenADateHasATimeZone_KeepsWhatItsClockSays(DateTimeKind kind)
    {
        var time = new DateTime(2024, 7, 1, 9, 30, 0);

        Assert.Equal(Plot.ToX(time), Plot.ToX(DateTime.SpecifyKind(time, kind)));
    }

    [Fact]
    public void DateX_WhenSet_WritesTheTimesAndEachNewDayBelow()
    {
        var plot = new Plot { DateX = true, XLabel = "Time", XLimits = (Hour(0), Hour(48)) };
        plot.Scatter([Hour(12)], [1]);

        var figure = new SvgFigure(plot.ToSvg());

        // noon on the first of two days is a quarter of the way along
        var (left, _, right, bottom) = figure.Frame;
        Assert.Equal(
            left + (right - left) / 4,
            (double)Assert.Single(figure.Shapes("circle")).Attribute("cx")!,
            tolerance: 0.01);

        var texts = figure.Shapes("text")
            .Where(text => (string?)text.Attribute("text-anchor") == "middle")
            .ToLookup(text => (double)text.Attribute("y")! - bottom, text => text.Value);
        Assert.Equal(["00:00", "06:00", "12:00", "18:00", "00:00", "06:00", "12:00", "18:00", "00:00"], texts[18]);
        Assert.Equal(["31 Dec 2023", "1 Jan 2024", "2 Jan 2024"], texts[34]);
        Assert.Equal(["Time"], texts[56]);
        Assert.Equal((left + right) / 2, (double)figure.Text("1 Jan 2024").Attribute("x")!, tolerance: 0.01);
        Assert.True(bottom + 56 < figure.Height);

        // a day at the right end is centred on it, so half of its name needs room there
        Assert.True(figure.Width - right >= PlotLayout.EstimateWidth("1 Jan 2024", PlotLayout.FontSize) / 2);

        static double Hour(int hours) => Plot.ToX(new DateTime(2023, 12, 31).AddHours(hours));
    }

    [Fact]
    public void DateX_WhenTheFirstDayHasNoRoom_WritesOnlyTheNext()
    {
        var afternoon = Plot.ToX(new DateTime(2024, 1, 1, 15, 0, 0));
        var plot = new Plot { DateX = true, XLimits = (afternoon, afternoon + 1), YLimits = (0, 1) };

        var figure = new SvgFigure(plot.ToSvg(width: 300));

        // 18:00 and 00:00 are a quarter of about 220 pixels apart, and 1 Jan 2024 would need 72
        Assert.NotNull(figure.Text("18:00"));
        Assert.DoesNotContain(figure.Shapes("text"), text => text.Value == "1 Jan 2024");
        Assert.NotNull(figure.Text("2 Jan 2024"));
    }

    [Fact]
    public void DateX_WhenTheMachineHasAnotherCulture_StillWritesEnglishMonths()
    {
        var plot = new Plot { DateX = true };
        plot.Line([Day(2024, 3, 1), Day(2024, 8, 1)], [1, 2]);

        var original = CultureInfo.CurrentCulture;
        try
        {
            // dates there have Arabic names, and a calendar where this year is 1445
            CultureInfo.CurrentCulture = new CultureInfo("ar-SA");
            var figure = new SvgFigure(plot.ToSvg());

            Assert.NotNull(figure.Text("May"));
            Assert.NotNull(figure.Text("2024"));
        }
        finally
        {
            CultureInfo.CurrentCulture = original;
        }
    }

    [Fact]
    public void DateX_WhenAllDatesAreEqual_ShowsADayOnEachSide()
    {
        var points = new Plot { DateX = true };
        points.Scatter([Day(2024, 2, 29)], [1]);
        var bars = new Plot { DateX = true };
        bars.Histogram([Day(2024, 2, 29), Day(2024, 2, 29)]);

        Assert.NotNull(new SvgFigure(points.ToSvg()).Text("29 Feb 2024"));
        Assert.Equal(2, Assert.Single(bars.Series).BarWidth);
    }

    [Fact]
    public void Function_WhenXHasDates_IsGivenDays()
    {
        var start = Day(2024, 1, 1);
        var plot = new Plot { DateX = true };
        plot.Function(x => 3 + 0.5 * (x - start), start, Day(2024, 1, 11), samples: 11);

        Assert.Equal([3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8], Assert.Single(plot.Series).Upper);
    }

    [Fact]
    public void VectorField_WhenXHasDates_CanPointBackInTime()
    {
        var plot = new Plot { DateX = true };
        plot.VectorField((_, _) => (-1, 0), (Day(2024, 1, 1), Day(2024, 2, 1)), (0, 1));

        Assert.IsType<ArrowField>(Assert.Single(plot.Marks));
    }

    [Fact]
    public void DateX_WhenAValueIsNotADate_ThrowsAndLeavesPlotUnchanged()
    {
        var plot = new Plot { DateX = true };

        // seconds since 1970
        AssertRejects("x[1] is 1700000000, but must be a date, as Plot.ToX", () => plot.Line([1, 1.7e9], [1, 1]));
        AssertRejects("x is -1, but must be a date", () => plot.LineAtX(-1));
        AssertRejects("Max is", () => plot.XLimits = (Day(2024, 1, 1), 1.7e9));
        AssertRejects("Max is", () => plot.XLimits = (Day(2024, 1, 2), Day(2024, 1, 1)));
        Assert.Throws<ArgumentException>("XLimits", () => new Plot { XLimits = (-5, 5), DateX = true });
        Assert.Throws<InvalidOperationException>(() => plot.Bars(["a", "b"], [1, 2]));
        Assert.Throws<InvalidOperationException>(() => plot.BoxPlot(["a"], [[1, 2]]));
        Assert.Throws<InvalidOperationException>(() => new Plot { DateX = true, LogX = true });
        Assert.Throws<InvalidOperationException>(() => new Plot { LogX = true, DateX = true });

        Assert.Empty(plot.Marks);
    }

    [Fact]
    public void DateX_WhenThePlotIsNarrow_WritesEachYearUnderItsFirstMonth()
    {
        // side by side, "Dec 2023", "Jan 2024" and "Feb 2024" would run into each other
        var plot = new Plot { DateX = true, XLimits = (Day(2023, 11, 20), Day(2024, 2, 28)), YLimits = (0, 1) };

        var figure = new SvgFigure(plot.ToSvg(width: 300));

        Assert.Equal((double)figure.Text("Jan").Attribute("x")!, (double)figure.Text("2024").Attribute("x")!);
    }

    private static double Day(int year, int month, int day) => Plot.ToX(new DateOnly(year, month, day));
}
