using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

public class ScalingTests
{
    [Fact]
    public void Fit_WhenGivenWorkedExample_ReturnsMeanAndSampleStandardDeviation()
    {
        // mean = (1 + 3 + 8) / 3 = 4
        // variance = (9 + 1 + 16) / 2 = 13
        var scaling = Scaling.Fit([1, 3, 8]);

        Assert.Equal(4, scaling.Offset, precision: 12);
        Assert.Equal(Math.Sqrt(13), scaling.Scale, precision: 12);
    }

    [Fact]
    public void Fit_WhenValuesAreFarFromZero_KeepsTheSpread()
    {
        // squares of values this large are around 1e24, where doubles are more than 1e8 apart
        var scaling = Scaling.Fit([1e12 - 2, 1e12, 1e12 + 2]);

        Assert.Equal(1e12, scaling.Offset);
        Assert.Equal(2, scaling.Scale, precision: 12);
    }

    [Theory]
    [InlineData(1000, 1e-3)]
    [InlineData(10, 1e-5)]
    public void Fit_WhenTimestampsAreCloseTogether_KeepsTheSpread(int count, double step)
    {
        // n values a step apart have a sample variance of step^2 * n * (n + 1) / 12
        double[] time = [.. Enumerable.Range(0, count).Select(i => 1.7e9 + step * i)];

        var scaling = Scaling.Fit(time);

        // a double this large is only good to about 1e-7
        Assert.Equal(step * Math.Sqrt(count * (count + 1) / 12.0), scaling.Scale, tolerance: 1e-6);
    }

    [Fact]
    public void Fit_WhenValuesDifferOnlyByRounding_UsesScaleOfOne()
    {
        // 0.1 + 0.2 is 0.30000000000000004
        Assert.Equal(1, Scaling.Fit([0.1 + 0.2, 0.3, 0.3]).Scale);
    }

    [Theory]
    [InlineData(0.1)]
    [InlineData(0.1, 0.1, 0.1)]
    public void Fit_WhenValuesDoNotVary_UsesScaleOfOne(params double[] values)
    {
        var scaling = Scaling.Fit(values);

        Assert.Equal(0.1, scaling.Offset);
        Assert.Equal(1, scaling.Scale);
    }

    [Fact]
    public void Apply_WhenGivenItsOwnValues_ReturnsStandardUnitsInOrder()
    {
        // mean 6 and standard deviation 2
        double[] values = [8, 4, 6];
        var scaling = Scaling.Fit(values);

        Assert.Equal([1, -1, 0], scaling.Apply(values));
        Assert.Equal(2, scaling.Apply(10));
    }

    [Fact]
    public void Undo_WhenGivenScaledValue_ReturnsOriginalUnits()
    {
        var scaling = Scaling.Fit([8, 4, 6]);

        Assert.Equal(10, scaling.Undo(2));
        Assert.Equal(4, scaling.UndoSpread(2)); // 2 standard deviations of 2, with no offset
    }

    [Fact]
    public void Undo_WhenGivenAppliedValues_ReturnsTheOriginals()
    {
        double[] values = [1, 3, 8];
        var scaling = Scaling.Fit(values);

        var restored = scaling.Undo(scaling.Apply(values));

        Assert.Equal(values.Length, restored.Length);
        for (var i = 0; i < values.Length; i++)
        {
            Assert.Equal(values[i], restored[i], precision: 12);
        }
    }

    [Fact]
    public void Fit_WhenEmpty_Throws()
    {
        Assert.Throws<ArgumentException>("values", () => Scaling.Fit([]));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Fit_WhenValueIsNotFinite_ThrowsNamingItsPosition(double value)
    {
        var exception = Assert.Throws<ArgumentException>("values", () => Scaling.Fit([1, 2, value]));

        Assert.Contains("values[2]", exception.Message);
    }

    [Fact]
    public void Fit_WhenSpreadOverflows_Throws()
    {
        var exception = Assert.Throws<CalculationException>(() => Scaling.Fit([-1e200, 1e200]));

        Assert.Contains("too large", exception.Message);
    }
}
