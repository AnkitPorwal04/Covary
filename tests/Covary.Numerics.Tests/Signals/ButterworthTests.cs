using Covary.Numerics.Signals;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.Signals;

public class ButterworthTests
{
    private static readonly double[] Samples = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];

    [Fact]
    public void Next_WhenTheCutoffIsAQuarterOfTheSampleRate_AveragesOrSubtractsTwoSamples()
    {
        // order 1 is y' = rate * (x - y), and tan(pi / 4) = 1. That leaves the mean of the last two samples, and for a
        // high pass half of their difference. The first sample counts as having always been there
        var low = Butterworth.LowPass(order: 1, sampleRate: 4, cutoff: 1);
        var high = Butterworth.HighPass(order: 1, sampleRate: 4, cutoff: 1);

        AssertClose([2, 5, 9, 4], [low.Next(2), low.Next(8), low.Next(10), low.Next(-2)], 1e-15);
        AssertClose([0, 3, 1, -6], [high.Next(2), high.Next(8), high.Next(10), high.Next(-2)], 1e-15);
    }

    [Fact]
    public void Next_WhenComparedWithSciPy_Agrees()
    {
        // from scipy.signal.sosfilt(sos, samples, zi=sosfilt_zi(sos) * samples[0]), sos = butter(3, 2, fs=10)
        double[] expected =
        [
            3, 2.802937678152146, 2.393591837297361, 2.2404191644351865, 2.510626722184881,
            3.693474293883089, 5.633104853365934, 6.170509206992543, 5.13801381281494, 4.424541273664692
        ];

        var filter = Butterworth.LowPass(order: 3, sampleRate: 10, cutoff: 2);

        AssertClose(expected, [.. Samples.Select(filter.Next)], 1e-14);
    }

    [Fact]
    public void FilterBothWays_WhenComparedWithSciPy_Agrees()
    {
        // from scipy.signal.sosfiltfilt(sos, samples, padlen=9), with butter(2, 3, 'high', fs=10) and
        // butter(3, [1, 3], 'band', fs=10)
        double[] high =
        [
            0.0004510462151391853, -1.2888854054323737, 1.9861997504992246, -1.5248260124473514, -0.3380368371840352,
            2.3601357967671444, -2.714654038661185, 1.4441896870024407, -0.2399868023768734, 0.0006892829919199591
        ];
        double[] band =
        [
            0.12994925997479967, -0.49043491830964553, -1.9798153725483978, -1.6728935800241043, 1.0336376776596539,
            1.5793471822184655, -0.500762077674711, -0.22972428726285354, 1.3914016373418712, 0.11004494878004467
        ];

        AssertClose(high, Butterworth.HighPass(2, sampleRate: 10, cutoff: 3).FilterBothWays(Samples), 1e-14);
        AssertClose(band, Butterworth.BandPass(3, sampleRate: 10, low: 1, high: 3).FilterBothWays(Samples), 1e-14);
    }

    [Fact]
    public void AllThree_ForManyOrdersAndCutoffs_KeepTheShareOfTheFormula()
    {
        // for steps in time, tan(pi * frequency / sampleRate) takes the place of the frequency
        static double Tan(double frequency) => Math.Tan(Math.PI * frequency);
        static double Share(double ratio, int order) => 1 / Math.Sqrt(1 + Math.Pow(ratio, 2 * order));

        var random = new Random(1);
        for (var trial = 0; trial < 100; trial++)
        {
            var order = random.Next(1, 21);
            var low = 0.02 + 0.2 * random.NextDouble();
            var high = low + 0.02 + 0.2 * random.NextDouble();
            var frequency = random.Next(4) == 0 ? low : 0.01 + 0.48 * random.NextDouble();

            // the centre of a band keeps all, and its ends count as 1 from there
            var fromCenter = (Tan(frequency) * Tan(frequency) - Tan(low) * Tan(high))
                             / ((Tan(high) - Tan(low)) * Tan(frequency));

            Assert.Equal(
                Share(Tan(frequency) / Tan(low), order),
                ShareKept(Butterworth.LowPass(order, 1, low), frequency), 1e-12);
            Assert.Equal(
                Share(Tan(low) / Tan(frequency), order),
                ShareKept(Butterworth.HighPass(order, 1, low), frequency), 1e-12);
            Assert.Equal(
                Share(fromCenter, order), ShareKept(Butterworth.BandPass(order, 1, low, high), frequency), 1e-12);
        }
    }

    [Fact]
    public void Next_WhenTheCutoffIsFarBelowTheSampleRate_KeepsItsDigits()
    {
        // 2,000 samples after a step from 0 to 1, from the poles of the filter with 80 digits in Python's mpmath
        // the usual form adds up terms near 1 that cancel, and at 1e-5 SciPy 1.18 keeps about 9 decimals of them
        static double AfterAStep(Butterworth filter)
        {
            filter.Next(0);
            for (var t = 1; t < 2000; t++) filter.Next(1);
            return filter.Next(1);
        }

        Assert.Equal(9.71678430609130478e-6, AfterAStep(Butterworth.LowPass(4, 1, 1e-5)), 1e-18);
        Assert.Equal(3.30278186687870323e-10, AfterAStep(Butterworth.LowPass(3, 1, 1e-7)), 1e-22);
        Assert.Equal(0.982330991655807858, AfterAStep(Butterworth.BandPass(2, 1, 1e-6, 0.1)), 1e-13);
    }

    [Fact]
    public void LowPass_WhenAPeakPasses_MovesItOnlyWhenLive()
    {
        double[] peak = [.. Enumerable.Range(0, 401).Select(t => Math.Exp(-(t - 200) * (t - 200) / 800.0))];
        var filter = Butterworth.LowPass(order: 4, sampleRate: 1000, cutoff: 40);

        double[] live = [.. peak.Select(filter.Next)];
        var both = filter.FilterBothWays(peak);

        // order / (10 * cutoff) is 0.01 seconds, or 10 samples
        Assert.Equal(210, Array.IndexOf(live, live.Max()), tolerance: 1.0);
        Assert.Equal(200, Array.IndexOf(both, both.Max()));
        AssertClose(peak, both, 0.01);
    }

    [Fact]
    public void FilterBothWays_WhenSamplesAreConstantOrALine_LeavesThemAlone()
    {
        double[] constant = [.. Enumerable.Repeat(0.1, 100)];
        double[] line = [.. Enumerable.Range(0, 300).Select(t => 1e6 + 3.0 * t)];

        Assert.Equal(constant, Butterworth.LowPass(5, 1, 0.1).FilterBothWays(constant));
        Assert.All(Butterworth.HighPass(5, 1, 0.1).FilterBothWays(constant), value => Assert.Equal(0, value));
        Assert.All(Butterworth.BandPass(5, 1, 0.1, 0.3).FilterBothWays(constant), value => Assert.Equal(0, value));
        AssertClose(line, Butterworth.LowPass(5, 1, 0.1).FilterBothWays(line), 1e-8);
    }

    [Fact]
    public void FilterBothWays_AtTheEnds_GivesTheSamplesThemselves()
    {
        var random = new Random(1);
        double[] noise = [.. Enumerable.Range(0, 1000).Select(_ => random.NextDouble())];

        var low = Butterworth.LowPass(4, 1, 0.05).FilterBothWays(noise);

        Assert.Equal(noise[0], low[0], 1e-12);
        Assert.Equal(noise[^1], low[^1], 1e-12);
    }

    [Theory]
    [InlineData(1e-300)]
    [InlineData(1e300)]
    public void FilterBothWays_WhenUnitsChange_GivesTheSameAnswer(double unit)
    {
        var filter = Butterworth.LowPass(3, 10, 2);

        var scaled = filter.FilterBothWays([.. Samples.Select(sample => unit * sample)]);

        AssertClose(filter.FilterBothWays(Samples), [.. scaled.Select(value => value / unit)], 1e-14);
    }

    [Fact]
    public void Next_WhenACallFailsOrARecordingIsFilteredBetween_GoesOnAsBefore()
    {
        var filter = Butterworth.LowPass(3, 10, 2);
        var undisturbed = Butterworth.LowPass(3, 10, 2);

        foreach (var sample in Samples)
        {
            Assert.Throws<ArgumentOutOfRangeException>("sample", () => filter.Next(double.NaN));
            filter.FilterBothWays(Samples);

            Assert.Equal(undisturbed.Next(sample), filter.Next(sample));
        }
    }

    [Fact]
    public void FilterBothWays_WhenTheRecordingIsTooShort_SaysWhatItNeeds()
    {
        // one wave of 2 hertz is 500 samples, and one of the 1 hertz between 9 and 10 is 1,000
        var low = Butterworth.LowPass(2, sampleRate: 1000, cutoff: 2);
        var band = Butterworth.BandPass(2, sampleRate: 1000, low: 9, high: 10);

        Assert.Equal(500, low.FilterBothWays(new double[500]).Length);
        var error = Assert.Throws<ArgumentException>("samples", () => low.FilterBothWays(new double[499]));
        Assert.Contains("at least 500 samples", error.Message);
        error = Assert.Throws<ArgumentException>("samples", () => band.FilterBothWays(new double[999]));
        Assert.Contains("at least 1000 samples", error.Message);
    }

    [Fact]
    public void FilterBothWays_WhenTheOrderIsHigh_NeedsARecordingThatIsLongerThanItRings()
    {
        // the slowest pole of a continuous filter of order 20 fades as exp(-2 * pi * cutoff * sin(pi / 40) * time), so
        // by a factor of e in 1 / (2 * pi * sin(pi / 40)) = 2.03 periods
        var filter = Butterworth.LowPass(20, sampleRate: 1000, cutoff: 10);
        var error = Assert.Throws<ArgumentException>("samples", () => filter.FilterBothWays(new double[202]));
        Assert.Contains("at least 203 samples", error.Message);
    }

    [Fact]
    public void AllThree_WhenArgumentsAreInvalid_Throw()
    {
        Assert.Throws<ArgumentOutOfRangeException>("order", () => Butterworth.LowPass(0, 1000, 40));
        Assert.Throws<ArgumentOutOfRangeException>("order", () => Butterworth.BandPass(21, 1000, 40, 50));
        Assert.Throws<ArgumentOutOfRangeException>("sampleRate", () => Butterworth.LowPass(4, 0, 40));
        Assert.Throws<ArgumentOutOfRangeException>("cutoff", () => Butterworth.LowPass(4, 1000, 500));
        Assert.Throws<ArgumentOutOfRangeException>("cutoff", () => Butterworth.HighPass(4, 1000, double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("low", () => Butterworth.BandPass(4, 1000, 0, 50));
        Assert.Throws<ArgumentOutOfRangeException>("high", () => Butterworth.BandPass(4, 1000, 40, 500));
        Assert.Throws<ArgumentException>("low", () => Butterworth.BandPass(4, 1000, 50, 50));
        Assert.Throws<ArgumentException>("samples", () => Butterworth.LowPass(4, 4, 1).FilterBothWays([]));
        Assert.Throws<ArgumentException>(
            "samples", () => Butterworth.LowPass(4, 4, 1).FilterBothWays([1, 2, 3, double.PositiveInfinity]));
    }

    /// <summary>The share of a wave that comes through, from the transform of the response to a single 1.</summary>
    private static double ShareKept(Butterworth filter, double frequency)
    {
        filter.Next(0);
        var sum = Complex.Zero;
        for (var t = 0; t < 5000; t++)
        {
            sum += filter.Next(t == 0 ? 1 : 0) * Complex.FromPolarCoordinates(1, -2 * Math.PI * frequency * t);
        }

        return sum.Magnitude;
    }
}
