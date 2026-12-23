using Covary.Numerics.Algebra;
using Covary.Numerics.Signals;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Signals;

public class SavitzkyGolayTests
{
    [Fact]
    public void Smooth_WhenOneSampleIsOne_GivesTheWeightsOfTheTextbook()
    {
        double[] samples = [0, 0, 0, 0, 1, 0, 0, 0, 0];

        // Savitzky and Golay (1964): (-3, 12, 17, 12, -3) / 35 for a parabola over 5 samples
        // over 3, the parabola goes through all of them
        double[] expected = [-3 / 35.0, 12 / 35.0, 17 / 35.0, 12 / 35.0, -3 / 35.0];
        AssertClose(expected, SavitzkyGolay.Smooth(samples, window: 5)[2..7], 1e-15);
        AssertClose(samples, SavitzkyGolay.Smooth(samples, window: 3), 1e-15);
    }

    [Fact]
    public void Derivative_WhenOneSampleIsOne_GivesTheWeightsOfTheTextbook()
    {
        double[] samples = [0, 0, 0, 0, 1, 0, 0, 0, 0];

        // the best slope through 5 places is sum(place * sample) / 10. Seen from sample 2, the 1 is at place 2
        double[] expected = [0.2, 0.1, 0, -0.1, -0.2];
        AssertClose(expected, SavitzkyGolay.Derivative(samples, sampleRate: 1, window: 5)[2..7], 1e-15);
    }

    [Fact]
    public void BothMethods_WhenComparedWithSciPy_Agree()
    {
        // from scipy.signal.savgol_filter(samples, 5, 2) and savgol_filter(samples, 7, 3, deriv=1, delta=0.1)
        double[] samples = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        double[] smooth =
        [
            2.8571428571428585, 1.9714285714285715, 1.9428571428571417, 2.7142857142857135, 5.342857142857141,
            6.171428571428568, 5.257142857142855, 4.285714285714284, 3.742857142857141, 3.914285714285711
        ];
        double[] derivative =
        [
            -46.269841269841066, -6.0317460317459215, 17.539682539682573, 24.444444444444443, 8.730158730158719,
            5.515873015873022, -8.650793650793645, -12.34126984126978, -7.698412698412627, 5.277777777777883
        ];

        AssertClose(smooth, SavitzkyGolay.Smooth(samples, window: 5), 1e-14);
        AssertClose(derivative, SavitzkyGolay.Derivative(samples, sampleRate: 10, window: 7, degree: 3), 1e-12);
    }

    [Fact]
    public void BothMethods_WhenSamplesAreAPolynomialOfTheDegree_GiveItBackToTheEnds()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 60; trial++)
        {
            // over the places from -1 to 1, so that no power is far larger than the others
            var degree = random.Next(1, 21);
            var window = degree + 1 + random.Next(100);
            if (window % 2 == 0) window++;
            var count = window + random.Next(50);
            var curve = new Polynomial([.. Enumerable.Range(0, degree + 1).Select(_ => random.NextDouble() - 0.5)]);
            double[] places = [.. Enumerable.Range(0, count).Select(t => 2.0 * t / (count - 1) - 1)];
            double[] samples = [.. places.Select(curve.At)];
            double[] derivative = [.. places.Select(curve.Derivative().At)];

            AssertClose(samples, SavitzkyGolay.Smooth(samples, window, degree), 1e-13);
            AssertClose(derivative, SavitzkyGolay.Derivative(samples, (count - 1) / 2.0, window, degree), 1e-9);
        }
    }

    [Fact]
    public void Smooth_WhenAPeakIsNarrow_KeepsMoreOfItThanAMovingAverage()
    {
        // a bell with a height of 1, which is above 0.6 for 11 samples
        double[] peak = [.. Enumerable.Range(-50, 101).Select(t => Math.Exp(-t * t / 50.0))];

        Assert.Equal(0.99, SavitzkyGolay.Smooth(peak, window: 11)[50], 0.01);
        Assert.Equal(0.83, peak[45..56].Average(), 0.01);
    }

    [Theory]
    [InlineData(1e-300)]
    [InlineData(1e300)]
    public void BothMethods_WhenUnitsChange_GiveTheSameAnswer(double unit)
    {
        double[] samples = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        double[] scaled = [.. samples.Select(sample => unit * sample)];

        AssertClose(
            SavitzkyGolay.Smooth(samples, 5),
            [.. SavitzkyGolay.Smooth(scaled, 5).Select(value => value / unit)], 1e-14);
        AssertClose(
            SavitzkyGolay.Derivative(samples, 1, 5),
            [.. SavitzkyGolay.Derivative(scaled, 1, 5).Select(value => value / unit)], 1e-14);
    }

    [Theory]
    [InlineData(4, 2)] // even
    [InlineData(-5, 2)]
    [InlineData(3, 3)] // a cubic has 4 coefficients
    public void BothMethods_WhenWindowIsNotUsable_Throw(int window, int degree)
    {
        var samples = new double[20];

        Assert.Throws<ArgumentOutOfRangeException>("window", () => SavitzkyGolay.Smooth(samples, window, degree));
        Assert.Throws<ArgumentOutOfRangeException>(
            "window", () => SavitzkyGolay.Derivative(samples, 1, window, degree));
    }

    [Fact]
    public void BothMethods_WhenArgumentsAreInvalid_Throw()
    {
        Assert.Throws<ArgumentException>("samples", () => SavitzkyGolay.Smooth([], 5));
        Assert.Throws<ArgumentException>("samples", () => SavitzkyGolay.Smooth([1, 2, double.NaN], 3));
        Assert.Throws<ArgumentException>("samples", () => SavitzkyGolay.Smooth([1, 2, 3, 4], 5));
        Assert.Throws<ArgumentOutOfRangeException>("degree", () => SavitzkyGolay.Smooth(new double[30], 25, 0));
        Assert.Throws<ArgumentOutOfRangeException>("degree", () => SavitzkyGolay.Smooth(new double[30], 25, 21));
        Assert.Throws<ArgumentOutOfRangeException>("sampleRate", () => SavitzkyGolay.Derivative([1, 2, 3], 0, 3));
    }
}
