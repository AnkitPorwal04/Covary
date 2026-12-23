using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

public class RunningStatisticsTests
{
    [Fact]
    public void Add_WhenGivenWorkedExample_KeepsUpWithTheValues()
    {
        var running = new RunningStatistics();

        running.Add(1);
        Assert.Equal(1, running.Mean);

        // 1 and 3 are both 1 from their mean, so the variance is (1 + 1) / 1
        running.Add(3);
        Assert.Equal(2, running.Mean);
        Assert.Equal(2, running.SampleVariance);

        // the mean is 4, and the squared distances are 9 + 1 + 16 = 26
        running.Add(8);
        Assert.Equal(3, running.Count);
        Assert.Equal(4, running.Mean, precision: 14);
        Assert.Equal(13, running.SampleVariance, precision: 13);
        Assert.Equal(Math.Sqrt(13), running.SampleStandardDeviation, precision: 13);
    }

    [Fact]
    public void Add_WhenValuesAreTimestamps_KeepsItsAccuracy()
    {
        // expected values worked out with exact fractions in Python
        var running = RunningOver([1.7e9, 1.7e9 + 0.5, 1.7e9 + 1.25, 1.7e9 + 3, 1.7e9 + 4.75]);

        Assert.Equal(1700000001.9, running.Mean);
        Assert.Equal(3.83125, running.SampleVariance, precision: 12);
    }

    [Fact]
    public void Add_WhenManyLargeValuesTakeAStep_DoesNotLoseIt()
    {
        const int Count = 1_000_000;
        var running = new RunningStatistics();
        for (var i = 0; i < Count; i++) running.Add(i < Count / 10 ? 1e9 : 1e9 + 1);

        // 0.1 of the values are 0.9 below the mean, and 0.9 of them 0.1 above it, so the squares average 0.09
        // without the lost digits, the mean is 0.002 out and the variance 0.2%
        Assert.Equal(1e9 + 0.9, running.Mean);
        Assert.Equal(0.09 * Count / (Count - 1), running.SampleVariance, precision: 13);
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(1e9, 1)]
    [InlineData(0, 1e-100)]
    [InlineData(0, 1e100)]
    public void Add_WhenGivenAnotherInAnyOrder_MatchesAllTheValuesAtOnce(double center, double spread)
    {
        var random = new Random(1);
        for (var repeat = 0; repeat < 20; repeat++)
        {
            double[] values = [.. Enumerable.Range(0, 200).Select(_ => center + spread * random.NextDouble())];
            var cut = random.Next(values.Length + 1);
            var first = RunningOver(values[..cut]);
            var second = RunningOver(values[cut..]);

            var forwards = RunningOver([]);
            forwards.Add(first);
            forwards.Add(second);
            second.Add(first);

            foreach (var joined in new[] { forwards, second, RunningOver(values) })
            {
                Assert.Equal(values.Length, joined.Count);
                Assert.Equal(values.Mean(), joined.Mean, 1e-15 * values.Mean());
                Assert.Equal(values.SampleVariance(), joined.SampleVariance, 1e-13 * values.SampleVariance());
            }
        }
    }

    [Fact]
    public void Add_WhenGivenItself_CountsEveryValueTwice()
    {
        var running = RunningOver([1, 3]);

        running.Add(running);

        // 1, 3, 1, 3 have squared distances of 1 from their mean of 2, so the variance is 4 / 3
        Assert.Equal(4, running.Count);
        Assert.Equal(2, running.Mean);
        Assert.Equal(4 / 3.0, running.SampleVariance, precision: 14);
    }

    [Fact]
    public void SampleVariance_WhenValuesAreAllEqual_IsZero()
    {
        var running = RunningOver([0.7, 0.7, 0.7]);

        Assert.Equal(0.7, running.Mean);
        Assert.Equal(0, running.SampleVariance);
    }

    [Fact]
    public void Statistics_WhenThereAreTooFewValues_Throw()
    {
        var running = new RunningStatistics();
        running.Add(new RunningStatistics());

        Assert.Equal(0, running.Count);
        Assert.Throws<InvalidOperationException>(() => running.Mean);

        running.Add(7);
        Assert.Equal(7, running.Mean);
        Assert.Throws<InvalidOperationException>(() => running.SampleVariance);
        Assert.Throws<InvalidOperationException>(() => running.SampleStandardDeviation);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Add_WhenValueIsNotFinite_ThrowsAndKeepsWhatItHad(double bad)
    {
        var running = RunningOver([1, 3]);

        Assert.Throws<ArgumentOutOfRangeException>("value", () => running.Add(bad));
        Assert.Throws<ArgumentNullException>("other", () => running.Add(null!));

        Assert.Equal(2, running.Count);
        Assert.Equal(2, running.Mean);
    }

    [Fact]
    public void Statistics_WhenValuesAreTooFarApart_ThrowInsteadOfReturningInfinity()
    {
        // the distance between these is 3e308, and the largest double is about 1.8e308
        Assert.Throws<CalculationException>(() => RunningOver([-1.5e308, 1.5e308]).Mean);

        // these have a mean, but their squares cannot be held
        Assert.Throws<CalculationException>(() => RunningOver([-1e200, 1e200]).SampleVariance);
    }

    private static RunningStatistics RunningOver(double[] values)
    {
        var running = new RunningStatistics();
        foreach (var value in values) running.Add(value);

        return running;
    }
}
