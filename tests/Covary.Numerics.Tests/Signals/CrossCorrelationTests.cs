using Covary.Numerics.Signals;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Signals;

public class CrossCorrelationTests
{
    [Fact]
    public void Between_WhenGivenWorkedExample_MatchesHandWorking()
    {
        // the means are 4 and 2, which leaves [-2, 0, 0, 3, -1] and [-1, 1, 0]
        // so the value at each lag is signal[lag + 1] - signal[lag], over root(14 * 2). SciPy's correlate agrees
        var correlation = CrossCorrelation.Between([2, 4, 4, 7, 3], [1, 3, 2]);

        double[] differences = [0, -2, 2, 0, 3, -4, 1];
        Assert.Equal([-2, -1, 0, 1, 2, 3, 4], correlation.Lags);
        Assert.Equal(differences.Length, correlation.Values.Length);
        for (var i = 0; i < differences.Length; i++)
        {
            Assert.Equal(differences[i] / Math.Sqrt(28), correlation.Values[i], 1e-15);
        }

        // the rise from 1 to 3 comes 2 samples later, as the rise from 4 to 7
        Assert.Equal(2, correlation.Delay);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(37)]
    [InlineData(-120)]
    public void Delay_WhenASignalArrivesWithNoise_IsFound(int delay)
    {
        // the signal is 1000 samples of a longer recording, and the reference is the same but starts elsewhere
        // it has other units and a large offset, and noise as strong as itself
        var random = new Random(1);
        double[] recording = [.. Enumerable.Range(0, 1300).Select(_ => random.NextDouble())];
        double[] reference = recording[150..1150];
        double[] signal =
            [.. recording[(150 - delay)..(1150 - delay)].Select(value => 1e6 + 20 * (value + random.NextDouble()))];

        Assert.Equal(delay, CrossCorrelation.Between(signal, reference).Delay);
        Assert.Equal(-delay, CrossCorrelation.Between(reference, signal).Delay);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void Values_AtLagZero_AreTheCorrelation(double scale)
    {
        var random = new Random(1);
        double[] x = [.. Enumerable.Range(0, 50).Select(_ => scale * random.NextDouble())];
        double[] y = [.. x.Select(value => value / scale + random.NextDouble())];

        var correlation = CrossCorrelation.Between(x, y);

        Assert.Equal(x.Correlation(y), correlation.Values[Array.IndexOf(correlation.Lags, 0)], 1e-14);
    }

    [Fact]
    public void Between_WhenASignalIsComparedWithItself_PeaksAtEachPeriod()
    {
        // 20 periods of 12 samples. One period later only 19 of them overlap, which leaves 19 / 20
        double[] signal = [.. Enumerable.Range(0, 240).Select(t => Math.Sin(2 * Math.PI * t / 12))];

        var correlation = CrossCorrelation.Between(signal, signal);

        double At(int lag) => correlation.Values[Array.IndexOf(correlation.Lags, lag)];
        Assert.Equal(0, correlation.Delay);
        Assert.Equal(1, At(0), 1e-14);
        Assert.Equal(0.95, At(12), 1e-14);
        Assert.Equal(0.95, At(-12), 1e-14);
        Assert.Equal(-0.975, At(6), 1e-14);
        Assert.All(correlation.Values, value => Assert.InRange(value, -1, 1));
    }

    [Fact]
    public void Between_WhenRoundingWouldPassOne_IsOne()
    {
        // the squares of two unit vectors like these add up to 1.0000000000000002
        Assert.Equal(1, CrossCorrelation.Between([7, 0], [7, 0]).Values.Max());
    }

    [Fact]
    public void Delay_WhenTheCallerSortsTheValues_StaysTheSame()
    {
        // the pulse comes 3 samples later
        var correlation = CrossCorrelation.Between([0, 0, 0, 0, 0, 1, 3, 1, 0, 0], [0, 0, 1, 3, 1, 0, 0, 0, 0, 0]);

        Array.Sort(correlation.Values);
        Array.Reverse(correlation.Lags);

        Assert.Equal(3, correlation.Delay);
    }

    [Fact]
    public void Between_WhenThereIsNoAnswer_ThrowsNamingTheList()
    {
        double[] varying = [1, 2, 3];

        var signal = Assert.Throws<CalculationException>(() => CrossCorrelation.Between([2, 2, 2], varying));
        var reference = Assert.Throws<CalculationException>(() => CrossCorrelation.Between(varying, [5]));
        Assert.Contains("signal does not vary", signal.Message);
        Assert.Contains("reference does not vary", reference.Message);

        Assert.Throws<ArgumentException>("signal", () => CrossCorrelation.Between([], varying));
        var error = Assert.Throws<ArgumentException>(
            "reference", () => CrossCorrelation.Between(varying, [1, double.NaN]));
        Assert.Contains("reference[1]", error.Message);
    }
}
