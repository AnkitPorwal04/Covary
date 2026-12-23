using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class EffectSizeTests
{
    [Fact]
    public void CohensD_WhenGivenWorkedExample_ReturnsExpectedValues()
    {
        // the means are 4 and 3, and both groups have a standard deviation of 2, so d = 1 / 2
        var effect = EffectSize.CohensD([2, 4, 6], [1, 3, 5], confidence: 0.95);

        // the standard error is root(1/3 + 1/3 + 0.5^2 / (2 * 6)), and the middle 95% of a normal ends at 1.96 of them
        var margin = 1.959963984540054 * Math.Sqrt(2 / 3.0 + 0.25 / 12);
        Assert.Equal(0.5, effect.Value, precision: 14);
        Assert.Equal(0.5 - margin, effect.Interval.Lower, precision: 14);
        Assert.Equal(0.5 + margin, effect.Interval.Upper, precision: 14);
        Assert.Equal(0.95, effect.Interval.Confidence);
    }

    [Fact]
    public void CohensD_WhenGivenCars_AgreesWithR()
    {
        // miles per gallon with an automatic and with a manual gearbox, from R's mtcars
        double[] automatic = [
            21.4, 18.7, 18.1, 14.3, 24.4, 22.8, 19.2, 17.8, 16.4, 17.3,
            15.2, 10.4, 10.4, 14.7, 21.5, 15.5, 15.2, 13.3, 19.2];
        double[] manual = [21, 21, 22.8, 32.4, 30.4, 33.9, 27.3, 26, 30.4, 15.8, 19.7, 15, 21.4];

        var effect = EffectSize.CohensD(automatic, manual, 0.95);

        // the documentation of cohens_d in R's effectsize has -1.48 and [-2.27, -0.67]
        // its interval comes from the noncentral t distribution, so the last digit can differ
        Assert.Equal(-1.48, effect.Value, precision: 2);
        Assert.Equal(-2.27, effect.Interval.Lower, tolerance: 0.02);
        Assert.Equal(-0.67, effect.Interval.Upper, tolerance: 0.02);
    }

    [Theory]
    [InlineData(1e-100, 0)]
    [InlineData(1e100, 0)]
    [InlineData(1, 1e9)]
    public void CohensD_WhenUnitsChange_GivesTheSameAnswer(double scale, double offset)
    {
        double[] first = [.. new double[] { 2, 4, 6 }.Select(value => scale * value + offset)];
        double[] second = [.. new double[] { 1, 3, 5 }.Select(value => scale * value + offset)];

        Assert.Equal(0.5, EffectSize.CohensD(first, second, 0.95).Value, precision: 14);
        Assert.Equal(-0.5, EffectSize.CohensD(second, first, 0.95).Value, precision: 14);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void CohensD_WhenRepeatedForManySamples_ContainsTheTrueEffectAlmostAsOftenAsItSays(double trueEffect)
    {
        const int Samples = 10_000;
        var treated = Normal.FromStandardDeviation(trueEffect, 1);
        var control = Normal.FromStandardDeviation(0, 1);
        var random = new Random(1);

        var hits = 0;
        for (var i = 0; i < Samples; i++)
        {
            var interval = EffectSize.CohensD(treated.Sample(random, 10), control.Sample(random, 10), 0.95).Interval;
            if (interval.Lower <= trueEffect && trueEffect <= interval.Upper) hits++;
        }

        // a million samples in Python's NumPy gave 0.946 for both
        AssertShare(0.946, hits, Samples);
    }

    [Fact]
    public void CohensD_WhenArgumentsAreInvalid_Throws()
    {
        Assert.Throws<ArgumentException>("first", () => EffectSize.CohensD([1], [1, 2], 0.95));
        Assert.Throws<ArgumentException>("second", () => EffectSize.CohensD([1, 2], [], 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => EffectSize.CohensD([1, 2], [1, 2], 95));
        Assert.Throws<CalculationException>(() => EffectSize.CohensD([1, 1], [2, 2], 0.95));
    }

    [Fact]
    public void CohensD_WhenTheDeviationIsTooSmallToCompareWith_Throws()
    {
        // some squares of values near 1e-162 round to 0, and next to 1e170 the deviation of 1 and 2 is nothing
        double[] first = [2e-162, 4e-162, 6e-162, 5e-162];
        double[] second = [1e-162, 3e-162, 5e-162, 9e-162, 2e-162];

        Assert.Throws<CalculationException>(() => EffectSize.CohensD(first, second, 0.95));
        Assert.Throws<CalculationException>(() => EffectSize.CohensD([1e170, 1e170], [1, 2], 0.95));
    }
}
