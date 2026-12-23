using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Sampling;

public class HaltonSequenceTests
{
    [Fact]
    public void Sample_WhenNothingIsShuffled_MirrorsTheDigitsOfTheIndex()
    {
        // 0 to 5 in base 2 are 0, 1, 10, 11, 100, 101, and in base 3 they are 0, 1, 2, 10, 11, 12
        var points = HaltonSequence.Sample(new NoShuffle(), count: 1001, dimensions: 10);

        AssertClose([0, 1 / 2.0, 1 / 4.0, 3 / 4.0, 1 / 8.0, 5 / 8.0], points.Column(0)[..6], 1e-15);
        AssertClose([0, 1 / 3.0, 2 / 3.0, 1 / 9.0, 4 / 9.0, 7 / 9.0], points.Column(1)[..6], 1e-15);

        // the tenth prime is 29, and 1000 = 1 * 29^2 + 5 * 29 + 14, so it becomes 14/29 + 5/29^2 + 1/29^3
        // scipy.stats.qmc.Halton(10, scramble=False) gives the same. Here each point is half of the last place further
        // on, which is 1e-15 in base 29
        Assert.Equal(11920.0 / 24389, points[1000, 9], 1e-14);
    }

    [Fact]
    public void Sample_WhenCountFitsTheBases_PutsOnePointInEveryBox()
    {
        // cut the square into 8 by 9 boxes. 8 = 2^3 and 9 = 3^2, so 72 points have one in each
        var square = HaltonSequence.Sample(new Random(1), count: 72, dimensions: 2);
        var boxes = Enumerable.Range(0, 72).Select(i => ((int)(8 * square[i, 0]), (int)(9 * square[i, 1])));
        Assert.Equal(72, boxes.Distinct().Count());

        // the same for one box in each of 2 * 3 * 5 * 7 * 11 = 2310
        int[] bases = [2, 3, 5, 7, 11];
        var points = HaltonSequence.Sample(new Random(2), count: 2310, dimensions: 5);
        var cells = Enumerable.Range(0, 2310).Select(i =>
            string.Join(' ', bases.Select((numberBase, j) => (int)(numberBase * points[i, j]))));
        Assert.Equal(2310, cells.Distinct().Count());
    }

    [Fact]
    public void Sample_WhenAveragingInFiveDimensions_IsMuchCloserThanRandomPoints()
    {
        // the average of e^x from 0 to 1 is e - 1, and the inputs are independent, so the averages multiply
        static double AverageOf(Matrix<double> points) => Enumerable.Range(0, points.Rows)
            .Average(i => Math.Exp(points.Row(i).ToArray().Sum()));
        var exact = Math.Pow(Math.E - 1, 5);

        // the typical error of 10 draws of 1000 points
        // one Random for all of them, because seeds in a row, such as 0 to 9, give related draws
        double TypicalError(Func<Random, Matrix<double>> draw)
        {
            var random = new Random(1);
            return Math.Sqrt(Enumerable.Range(0, 10).Average(_ => Math.Pow(AverageOf(draw(random)) - exact, 2)));
        }

        var even = TypicalError(random => HaltonSequence.Sample(random, 1000, 5));
        var scattered = TypicalError(random => Matrix<double>.Create(1000, 5, (_, _) => random.NextDouble()));

        Assert.True(even < scattered / 10, $"{even} against {scattered}");
    }

    [Fact]
    public void Sample_WhenRepeated_GivesAConfidenceIntervalForAnIntegral()
    {
        // the expected value of (x + y)^2 for two independent standard normals is 1 + 1 = 2
        var normal = Normal.FromVariance(0, 1);
        var random = new Random(1);
        var estimates = Enumerable.Range(0, 10).Select(_ =>
        {
            var points = HaltonSequence.Sample(random, count: 100, dimensions: 2);
            return Enumerable.Range(0, 100).Average(i =>
                Math.Pow(normal.Quantile(points[i, 0]) + normal.Quantile(points[i, 1]), 2));
        }).ToArray();

        var interval = ConfidenceInterval.ForMean(estimates, 0.99);

        Assert.InRange(2, interval.Lower, interval.Upper);
        Assert.True(interval.Upper - interval.Lower < 0.3);
    }

    [Fact]
    public void Sample_WhenEveryDigitIsTheSmallestOrLargest_StaysInsideZeroToOne()
    {
        // index 0 has only digits of 0. They stay 0, or are swapped with the largest
        var smallest = HaltonSequence.Sample(new NoShuffle(), count: 1, dimensions: 50).Row(0).ToArray();
        var largest = HaltonSequence.Sample(new SwapWithLast(), count: 1, dimensions: 50).Row(0).ToArray();

        Assert.All(smallest, value => Assert.InRange(value, double.Epsilon, 1e-12));
        Assert.All(largest, value => Assert.InRange(value, 1 - 1e-12, Math.BitDecrement(1.0)));
    }

    [Fact]
    public void Sample_WhenCountIsLarger_StartsWithTheSamePoints()
    {
        var few = HaltonSequence.Sample(new Random(1), count: 10, dimensions: 3);
        var many = HaltonSequence.Sample(new Random(1), count: 100, dimensions: 3);

        AssertClose(few, Matrix<double>.Create(10, 3, (i, j) => many[i, j]), 0);
    }

    [Fact]
    public void Sample_WhenSizesAreNotUsable_NamesTheProblem()
    {
        Assert.Throws<ArgumentOutOfRangeException>("count", () => HaltonSequence.Sample(new Random(1), -1, 2));
        Assert.Throws<ArgumentOutOfRangeException>("dimensions", () => HaltonSequence.Sample(new Random(1), 10, 0));
    }

    /// <summary>Shuffle swaps each entry with one from its own place on, so this leaves all of them alone.</summary>
    private sealed class NoShuffle : Random
    {
        public override int Next(int minValue, int maxValue) => minValue;
    }

    private sealed class SwapWithLast : Random
    {
        public override int Next(int minValue, int maxValue) => maxValue - 1;
    }
}
