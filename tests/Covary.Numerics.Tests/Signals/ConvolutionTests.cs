using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Signals;

public class ConvolutionTests
{
    [Fact]
    public void Of_WhenGivenTwoDice_CountsTheWaysToEachTotal()
    {
        // one way to each of 1 to 6 on both dice, so entry k counts the ways to a total of k + 2
        double[] die = [1, 1, 1, 1, 1, 1];

        Assert.Equal([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1], Convolution.Of(die, die));
    }

    [Fact]
    public void Of_WhenGivenCoefficients_MultipliesPolynomials()
    {
        // (1 + 2x + 3x^2) * (4 + 5x) = 4 + 13x + 22x^2 + 15x^3
        Assert.Equal([4, 13, 22, 15], Convolution.Of([1, 2, 3], [4, 5]));
        Assert.Equal([4, 13, 22, 15], Convolution.Of([4, 5], [1, 2, 3]));
    }

    [Fact]
    public void Of_WhenGivenWeights_SmoothsASignal()
    {
        double[] signal = [6, 6, 9, 6, 6];
        double[] weights = [1 / 3.0, 1 / 3.0, 1 / 3.0];

        var smooth = Convolution.Of(signal, weights);

        // each entry is the mean of itself and its neighbours: (6 + 6 + 9) / 3 = 7
        // at an end one neighbour is missing and counts as 0: (0 + 6 + 6) / 3 = 4
        AssertClose([4, 7, 7, 7, 4], smooth[1..^1], 1e-14);
        AssertClose([7, 7, 7], smooth[2..^2], 1e-14);
    }

    [Fact]
    public void BothMethods_WhenComparedWithSciPy_Agree()
    {
        // from scipy.signal.convolve
        double[] a = [1, -2, 3.5, 0.25];
        double[] b = [0.5, 4, -1];
        double[] expected = [0.5, 3, -7.25, 16.125, -2.5, -0.25];

        Assert.Equal(expected, Convolution.Of(a, b));
        AssertClose(expected, Convolution.ByFourierTransform(a, b), 1e-14);
    }

    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(1, 7, 1)]
    [InlineData(8, 9, 1)] // 16 entries, a power of 2
    [InlineData(9, 9, 1)] // 17, one more
    [InlineData(300, 41, 1)]
    [InlineData(300, 300, 1e-100)]
    [InlineData(300, 300, 1e100)]
    public void BothMethods_WhenComparedWithTheDefinition_Agree(int countA, int countB, double scale)
    {
        var random = new Random(1);
        double[] a = [.. Enumerable.Range(0, countA).Select(_ => scale * (random.NextDouble() - 0.5))];
        double[] b = [.. Enumerable.Range(0, countB).Select(_ => random.NextDouble() - 0.5)];
        var expected = new double[countA + countB - 1];
        for (var i = 0; i < countA; i++)
        {
            for (var j = 0; j < countB; j++) expected[i + j] += a[i] * b[j];
        }

        var largest = Vector<double>.From(a).Norm * Vector<double>.From(b).Norm;
        AssertClose(expected, Convolution.Of(a, b), 1e-15 * largest);
        AssertClose(expected, Convolution.ByFourierTransform(a, b), 1e-15 * largest);
    }

    [Fact]
    public void ByFourierTransform_WhenListsAreLong_CountsEveryPair()
    {
        const int Count = 100_000;
        var ones = Enumerable.Repeat(1.0, Count).ToArray();

        // entry k has the k + 1 pairs (0, k), (1, k - 1), ..., (k, 0), until the lists run out
        var expected = Enumerable.Range(0, 2 * Count - 1).Select(k => Math.Min(k + 1.0, 2 * Count - 1 - k));

        AssertClose([.. expected], Convolution.ByFourierTransform(ones, ones), 1e-15 * Count);
    }

    [Fact]
    public void Of_WhenEntriesDifferGreatlyInSize_KeepsTheSmallOnes()
    {
        double[] a = [1, 1e-20, 1e-30];

        // entry 2 is 1e-30 + 1e-40 + 1e-30, and entry 4 is 1e-60
        var exact = Convolution.Of(a, a);
        Assert.Equal(2e-30 + 1e-40, exact[2], 1e-45);
        Assert.Equal(1e-60, exact[4], 1e-75);

        // the other method only promises them to a few times 1e-16
        AssertClose(exact, Convolution.ByFourierTransform(a, a), 1e-15);
    }

    [Fact]
    public void Of_WhenNumbersAreWhole_IsExact()
    {
        // (10^7 + 1)^2 = 10^14 + 2 * 10^7 + 1, with the powers of 10 kept apart
        Assert.Equal([1e14, 2e7, 1], Convolution.Of([1e7, 1], [1e7, 1]));
    }

    [Fact]
    public void BothMethods_WhenAListIsEmptyOrNotFinite_Throw()
    {
        double[] good = [1, 2];
        double[] bad = [1, double.NaN];

        Assert.Throws<ArgumentException>("a", () => Convolution.Of([], good));
        Assert.Throws<ArgumentException>("b", () => Convolution.Of(good, []));
        Assert.Throws<ArgumentException>("a", () => Convolution.ByFourierTransform([], good));
        Assert.Throws<ArgumentException>("b", () => Convolution.ByFourierTransform(good, []));

        var a = Assert.Throws<ArgumentException>("a", () => Convolution.Of(bad, good));
        var b = Assert.Throws<ArgumentException>("b", () => Convolution.ByFourierTransform(good, bad));
        Assert.Contains("a[1]", a.Message);
        Assert.Contains("b[1]", b.Message);
    }
}
