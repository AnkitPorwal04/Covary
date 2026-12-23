using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class BootstrapTests
{
    [Theory]
    [InlineData(0.4, 2, 2)] // leaves out 0.3 on each side, so it reaches neither the 1s nor the 9s
    [InlineData(0.6, 1, 9)] // leaves out 0.2, which is less than 7/27
    public void ConfidenceIntervalFor_WhenEveryResampleCanBeListed_EndsWhereTheirMediansDo(
        double confidence, double lower, double upper)
    {
        // three draws from 1, 2, 9 have a median of 1 if at least two of them are 1
        // there are 27 resamples, and 7 of those: 1 1 1, and three orders each of 1 1 2 and 1 1 9
        // the same goes for 9, so the medians are 1, 2 and 9 with probabilities 7/27 = 0.26, 13/27 and 7/27
        double[] sample = [1, 2, 9];

        var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.Median(), confidence, new Random(1));

        Assert.Equal(new ConfidenceInterval(lower, upper, confidence), interval);
    }

    [Theory]
    [InlineData(500, 25, 975)] // in the middle of the resamples, so nothing moves
    [InlineData(700, 180.802228971069, 998.683471458537)]
    [InlineData(100, 0.00311367181709385, 274.722536115934)]
    public void ConfidenceIntervalFor_WhenTheSampleIsNotInTheMiddle_MovesBothEnds(
        double ofSample, double lower, double upper)
    {
        // the statistic of the sample comes first, and then a count gives the resamples 0 to 1,000
        // for 700, a share of 700.5 / 1001 is below, so bias = quantile(0.6998) = 0.5238 on the scale of a normal
        // the lower end is then at the share below 2 * 0.5238 - 1.96, which is 0.18. The digits are from mpmath
        var values = new Queue<double>([ofSample, .. Enumerable.Range(0, 1_001)]);

        var interval = Bootstrap.ConfidenceIntervalFor(
            [1, 2], _ => values.Dequeue(), 0.95, new Random(1), resamples: 1_001);

        Assert.Equal(lower, interval.Lower, precision: 8);
        Assert.Equal(upper, interval.Upper, precision: 8);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenResamplesVaryLessThanTheSample_CorrectsForThat()
    {
        // three draws from 0, 3, 3 are all equal with probability (1 + 8) / 27 = 1/3, and otherwise their variance is
        // 2, as that of the sample. Counting ties as half, a share of 2/3 is below, so bias = quantile(2/3) = 0.43
        // the middle 50% then starts at the share below 0.86 - 0.67, which is 0.57 and more than 1/3. Without the
        // correction it starts at 0.25, where the variance is 0
        double[] sample = [0, 3, 3];

        var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.PopulationVariance(), 0.5, new Random(1));

        Assert.Equal(new ConfidenceInterval(2, 2, 0.5), interval);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenStatisticIsTheMeanOfALargeSample_AgreesWithTheFormula()
    {
        var sample = Normal.FromStandardDeviation(170, 10).Sample(new Random(1), 1_000);

        var expected = ConfidenceInterval.ForMean(sample, 0.95);
        var actual = Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.95, new Random(2));

        // the end is the 2.5% quantile of 10,000 resamples. That share varies by root(0.025 * 0.975 / 10,000) = 0.0016
        // the density there is 0.058 per standard error, so the end moves by 0.0016 / 0.058 = 0.027 standard errors
        // allow 5 of those, and the standard error is 10 / root(1,000)
        var tolerance = 5 * 0.027 * 10 / Math.Sqrt(1_000);
        Assert.Equal(expected.Lower, actual.Lower, tolerance);
        Assert.Equal(expected.Upper, actual.Upper, tolerance);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenRepeatedForManySamples_ContainsTheTrueMedianAsOftenAsCounted()
    {
        // for 11 values, the interval runs from the 3rd smallest to the 3rd largest, because the median of a resample
        // is one of the 2 smallest with probability 0.007 and one of the 3 smallest with 0.051, either side of 0.025
        // it misses the true median when at most 2 of the 11 values fall on one side of it. Each side is as likely as
        // the other, so that is 2 * (1 + 11 + 55) / 2^11 = 0.065. This holds for any shape, such as waiting times
        const int Samples = 1_000;
        var waits = new Exponential(1);
        var random = new Random(1);

        // half of the waits are below log(2) / rate
        var hits = 0;
        for (var i = 0; i < Samples; i++)
        {
            var sample = waits.Sample(random, 11);
            var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.Median(), 0.95, random, resamples: 1_000);
            if (interval.Lower <= Math.Log(2) && Math.Log(2) <= interval.Upper) hits++;
        }

        AssertShare(1 - 2 * (1 + 11 + 55) / 2048.0, hits, Samples);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenObservationsHaveTwoParts_KeepsThemTogether()
    {
        // every price is twice the weight, so the ratio of the totals is 2 in any resample
        // drawing the prices and the weights separately would pair them up wrongly
        (double Price, double Weight)[] sample = [(2, 1), (6, 3), (16, 8)];

        var interval = Bootstrap.ConfidenceIntervalFor(
            sample, x => x.Sum(item => item.Price) / x.Sum(item => item.Weight), 0.95, new Random(1));

        Assert.Equal(new ConfidenceInterval(2, 2, 0.95), interval);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenStatisticIsTheMaximum_MissesTheTrueOne()
    {
        // the numbers go up to 1, but the largest of 50 is below that, and a resample cannot go beyond it
        var sample = new Uniform(0, 1).Sample(new Random(1), 50);

        var interval = Bootstrap.ConfidenceIntervalFor(sample, x => x.Max(), 0.95, new Random(2));

        Assert.Equal(sample.Max(), interval.Upper);
        Assert.True(interval.Upper < 1);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenSeedIsTheSame_GivesTheSameIntervalAndLeavesTheSampleInOrder()
    {
        double[] sample = [5, 1, 3];

        var once = Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.9, new Random(1));
        var again = Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.9, new Random(1));

        Assert.Equal(once, again);
        Assert.Equal([5, 1, 3], sample);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenGivenOneValue_Throws()
    {
        double[] sample = [5];

        Assert.Throws<ArgumentException>(
            "sample", () => Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.95, new Random(1)));
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenStatisticIsNotFinite_ThrowsWithItsValue()
    {
        double[] sample = [1, 2];

        var ofSample = Assert.Throws<CalculationException>(
            () => Bootstrap.ConfidenceIntervalFor(sample, _ => double.NaN, 0.95, new Random(1)));
        var ofResample = Assert.Throws<CalculationException>(
            () => Bootstrap.ConfidenceIntervalFor(sample, x => 1 / (x[1] - x[0]), 0.95, new Random(1)));

        Assert.Contains("statistic of the sample is NaN", ofSample.Message);
        Assert.Contains("the same value every time", ofResample.Message);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenEveryResampleGivesLess_Throws()
    {
        // all 20 values are different, and one resample in 40 million has them all
        double[] sample = [.. Enumerable.Range(1, 20)];

        var error = Assert.Throws<CalculationException>(
            () => Bootstrap.ConfidenceIntervalFor(sample, x => x.Distinct().Count(), 0.95, new Random(1)));

        Assert.Contains("Every resample gives less than the sample, 20", error.Message);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenAResampleHasNoAnswer_SaysThatItWasAResample()
    {
        // these have a correlation, but 1 in 9 resamples is one pair three times, which has none
        (double X, double Y)[] sample = [(1, 2), (2, 1), (3, 5)];
        double Correlation((double X, double Y)[] pairs) =>
            pairs.Select(pair => pair.X).ToArray().Correlation(pairs.Select(pair => pair.Y).ToArray());

        Assert.True(double.IsFinite(Correlation(sample)));
        var exception = Assert.Throws<CalculationException>(
            () => Bootstrap.ConfidenceIntervalFor(sample, Correlation, 0.95, new Random(1)));

        Assert.Contains("resample", exception.Message);
        Assert.Contains("x does not vary", exception.InnerException?.Message);
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenTheStatisticHasAMistake_LeavesItsExceptionAlone()
    {
        double[] sample = [1, 2];

        // 95 should be 0.95
        Assert.Throws<ArgumentOutOfRangeException>(
            "probability", () => Bootstrap.ConfidenceIntervalFor(sample, x => x.Quantile(95), 0.95, new Random(1)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(95)]
    [InlineData(double.NaN)]
    public void ConfidenceIntervalFor_WhenConfidenceIsNotInsideZeroToOne_Throws(double confidence)
    {
        double[] sample = [1, 2];

        Assert.Throws<ArgumentOutOfRangeException>(
            "confidence", () => Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), confidence, new Random(1)));
    }

    [Fact]
    public void ConfidenceIntervalFor_WhenThereAreNoResamples_Throws()
    {
        double[] sample = [1, 2];

        Assert.Throws<ArgumentOutOfRangeException>(
            "resamples",
            () => Bootstrap.ConfidenceIntervalFor(sample, x => x.Mean(), 0.95, new Random(1), resamples: 0));
    }
}
