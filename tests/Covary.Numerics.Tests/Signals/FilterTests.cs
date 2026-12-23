using Covary.Numerics.Regression;
using Covary.Numerics.Signals;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Signals;

public class FilterTests
{
    [Fact]
    public void BothMethods_WhenSignalHasASlowAndAFastWave_SeparateThem()
    {
        var slow = Wave(frequency: 2, amplitude: 3);
        var fast = Wave(frequency: 100, amplitude: 1);
        var signal = Add(slow, fast);

        var low = Filter.LowPass(signal, sampleRate: 1000, cutoff: 40);
        var high = Filter.HighPass(signal, sampleRate: 1000, cutoff: 40);

        // each has its height and no delay, away from the ends
        AssertClose(slow[100..^100], low[100..^100], 1e-4);
        AssertClose(fast[100..^100], high[100..^100], 1e-4);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(86_400)] // per day in place of per second
    public void BothMethods_WhenComparedWithSciPy_Agree(double unit)
    {
        // from scipy.ndimage.convolve1d(samples, weights, mode='mirror'), and the samples minus that, with
        // weights = scipy.signal.firwin(11, 2, fs=10, window='hann'). The first and last of those 11 weights are 0
        // here 1.6 * 10 / 4 = 4 samples on each side make 9 weights
        double[] samples = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        double[] low =
        [
            2.095798141068582, 2.1460795556517542, 2.3491504652147888, 3.277221289457787, 4.836236467639523,
            5.651576059173101, 5.301831655006211, 4.726109319526273, 4.463177800584207, 4.401436634424117
        ];
        double[] high =
        [
            0.904201858931418, -1.1460795556517542, 1.6508495347852112, -2.277221289457787, 0.16376353236047692,
            3.3484239408268994, -3.301831655006211, 1.2738906804737269, 0.5368221994157931, -1.4014366344241171
        ];

        AssertClose(low, Filter.LowPass(samples, 10 * unit, 2 * unit, 4 * unit), 1e-14);
        AssertClose(high, Filter.HighPass(samples, 10 * unit, 2 * unit, 4 * unit), 1e-14);
    }

    [Theory]
    [InlineData(30, 1)]
    [InlineData(40, 0.5)] // the cutoff
    [InlineData(50, 0)]
    public void LowPass_WhenAWaveIsNearTheCutoff_KeepsAShareOfIt(double frequency, double share)
    {
        var wave = Wave(frequency, amplitude: 1);

        var low = Filter.LowPass(wave, sampleRate: 1000, cutoff: 40);

        AssertClose([.. wave[100..^100].Select(value => share * value)], low[100..^100], 0.01);
    }

    [Fact]
    public void LowPass_ForManyCutoffsAndWidths_FallsWithinTheWidth()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 200; trial++)
        {
            // per sample, so half the sample rate is 0.5
            var cutoff = 0.01 + 0.48 * random.NextDouble();
            var width = 2 * Math.Min(cutoff, 0.5 - cutoff) * (0.1 + 0.9 * random.NextDouble());

            // a single 1 gives back the weights, and a wave through symmetric weights is multiplied by
            // sum_j(weight_j * cos(2 * pi * frequency * j))
            var middle = 2 * (int)Math.Ceiling(1.6 / width);
            var impulse = new double[2 * middle + 1];
            impulse[middle] = 1;
            var weights = Filter.LowPass(impulse, 1, cutoff, width);
            double Share(double frequency) =>
                weights.Select((weight, i) => weight * Math.Cos(2 * Math.PI * frequency * (i - middle))).Sum();

            Assert.Equal(1, Share(0), 1e-13);
            Assert.Equal(1, Share(cutoff - width / 2), 0.02);
            Assert.Equal(0.5, Share(cutoff), 0.01);
            Assert.Equal(0, Share(cutoff + width / 2), 0.02);
            Assert.Equal(0, Share(0.5), 0.02);
        }
    }

    [Fact]
    public void BothMethods_WhenSignalIsConstant_AreExact()
    {
        double[] constant = [.. Enumerable.Repeat(0.1, 200)];

        Assert.Equal(constant, Filter.LowPass(constant, sampleRate: 1000, cutoff: 40));
        Assert.All(Filter.HighPass(constant, sampleRate: 1000, cutoff: 40), value => Assert.Equal(0, value));
    }

    [Theory]
    [InlineData(0, 1e-15)]
    [InlineData(1e6, 1e-9)] // doubles near 1e6 are 1e-10 apart
    public void LowAndHighPass_WhenAdded_GiveTheSignal(double level, double tolerance)
    {
        var random = new Random(1);
        double[] signal = [.. Enumerable.Range(0, 1000).Select(_ => level + random.NextDouble())];

        var low = Filter.LowPass(signal, sampleRate: 1000, cutoff: 40, width: 10);
        var high = Filter.HighPass(signal, sampleRate: 1000, cutoff: 40, width: 10);

        AssertClose(signal, Add(low, high), tolerance);
    }

    [Fact]
    public void HighPass_OfALowPass_KeepsTheWavesBetween()
    {
        var middle = Wave(frequency: 50, amplitude: 1);
        var signal = Add(Add(Wave(frequency: 5, amplitude: 2), middle), Wave(frequency: 200, amplitude: 3));

        var band = Filter.HighPass(Filter.LowPass(signal, sampleRate: 1000, cutoff: 100), sampleRate: 1000, cutoff: 25);

        AssertClose(middle[200..^200], band[200..^200], 0.005);
    }

    [Fact]
    public void LowPass_WhenRecordingIsTooShort_SaysWhatToDo()
    {
        // 1.6 * 1000 / 20 = 80 samples on each side of a value
        Assert.Equal(81, Filter.LowPass(new double[81], sampleRate: 1000, cutoff: 40).Length);

        var error = Assert.Throws<ArgumentException>(
            "samples", () => Filter.LowPass(new double[80], sampleRate: 1000, cutoff: 40));
        Assert.Contains("needs more than 80 samples, but there are 80.", error.Message);
        Assert.Contains("up to 80 here, which needs more than 20,", error.Message);
    }

    [Fact]
    public void LowPass_WhenHalfOfTheCutoffDoesNotFit_TakesTheWidestThatDoes()
    {
        var samples = Wave(frequency: 100, amplitude: 1);

        // 450 is 50 below half the sample rate
        Assert.Equal(Filter.LowPass(samples, 1000, 450, width: 100), Filter.LowPass(samples, 1000, 450));
    }

    [Fact]
    public void HighPass_WhenADriftIsLarge_NeedsALineSubtractedFirst()
    {
        double[] times = [.. Enumerable.Range(0, 1000).Select(t => t / 1000.0)];
        var wave = Wave(frequency: 20, amplitude: 1);
        var signal = Add(wave, [.. times.Select(t => 1000 * t)]);

        var direct = Filter.HighPass(signal, sampleRate: 1000, cutoff: 5);
        var residuals = LinearRegression.Fit(times, signal).Residuals;
        var level = Filter.HighPass(residuals, sampleRate: 1000, cutoff: 5);

        Assert.True(Math.Abs(direct[0] - wave[0]) > 10);
        AssertClose(wave, level, 0.3);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(500)] // half the sample rate
    [InlineData(double.NaN)]
    public void BothMethods_WhenCutoffIsNotUsable_Throw(double cutoff)
    {
        var samples = new double[1000];

        Assert.Throws<ArgumentOutOfRangeException>("cutoff", () => Filter.LowPass(samples, 1000, cutoff));
        Assert.Throws<ArgumentOutOfRangeException>("cutoff", () => Filter.HighPass(samples, 1000, cutoff));
    }

    [Theory]
    [InlineData(40, 0.0)]
    [InlineData(40, double.NaN)]
    [InlineData(40, 81.0)] // down to -0.5 hertz
    [InlineData(450, 101.0)] // up to 500.5 hertz
    public void LowPass_WhenWidthDoesNotFit_Throws(double cutoff, double width)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "width", () => Filter.LowPass(new double[1000], sampleRate: 1000, cutoff, width));
    }

    [Fact]
    public void LowPass_WhenSamplesAreNotUsable_Throws()
    {
        var error = Assert.Throws<ArgumentException>("samples", () => Filter.LowPass([1, double.NaN], 1000, 40));
        Assert.Contains("samples[1]", error.Message);

        Assert.Throws<ArgumentException>("samples", () => Filter.LowPass([], 1000, 40));
        Assert.Throws<ArgumentOutOfRangeException>("sampleRate", () => Filter.LowPass([1, 2], 0, 40));
    }

    /// <summary>A second of a sine, at 1,000 samples a second.</summary>
    private static double[] Wave(double frequency, double amplitude) =>
        [.. Enumerable.Range(0, 1000).Select(t => amplitude * Math.Sin(2 * Math.PI * frequency * t / 1000))];

    private static double[] Add(double[] a, double[] b) => [.. a.Zip(b, (x, y) => x + y)];
}
