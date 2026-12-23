using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class MultinomialTests
{
    [Fact]
    public void Members_WhenThereAreThreeOptions_MatchHandWorkedValues()
    {
        var multinomial = new Multinomial(trials: 10, [2, 5, 3]);

        // 10! / (2! * 5! * 3!) = 2520 sequences, each with a probability of 0.2^2 * 0.5^5 * 0.3^3
        Assert.Equal(0.08505, multinomial.Probability([2, 5, 3]), 1e-15);
        Assert.Equal(Math.Log(0.08505), multinomial.LogProbability([2, 5, 3]), 1e-14);

        AssertClose([2, 5, 3], multinomial.Mean, 1e-15);
        AssertClose(
            Matrix<double>.From([[1.6, -1, -0.6], [-1, 2.5, -1.5], [-0.6, -1.5, 2.1]]), multinomial.Covariance, 1e-15);
    }

    [Fact]
    public void Probability_OfAllCounts_AddsUpToOne()
    {
        var multinomial = new Multinomial(6, [2, 5, 3]);

        var total = 0.0;
        for (var first = 0; first <= 6; first++)
        {
            for (var second = 0; second <= 6 - first; second++)
            {
                total += multinomial.Probability([first, second, 6 - first - second]);
            }
        }

        Assert.Equal(1, total, 1e-14);
    }

    [Theory]
    [InlineData(10, 0.3)]
    [InlineData(2000, 0.999)]
    [InlineData(5, 1e-20)]
    public void Probability_WhenThereAreTwoOptions_IsThatOfABinomial(int trials, double probability)
    {
        var binomial = new Binomial(trials, probability);
        var multinomial = new Multinomial(trials, [probability, 1 - probability]);

        for (var successes = 0; successes <= trials; successes += 1 + trials / 10)
        {
            var expected = binomial.LogProbability(successes);

            Assert.Equal(expected, multinomial.LogProbability([successes, trials - successes]),
                1e-13 * Math.Max(1, Math.Abs(expected)));
        }

        Assert.Equal(binomial.Mean, multinomial.Mean[0], 1e-12 * binomial.Mean);
        Assert.Equal(binomial.Variance, multinomial.Covariance[0, 0], 1e-12 * binomial.Variance);
    }

    [Fact]
    public void LogProbability_WhenComparedWithHighPrecisionValues_Agrees()
    {
        // from mpmath, to 50 digits
        var rolls = new Multinomial(60, [1, 1, 1, 1, 1, 1]);
        Assert.Equal(-9.50387016846480063, rolls.LogProbability([10, 10, 10, 10, 10, 10]), 1e-13);

        var million = new Multinomial(1_000_000, [2, 5, 3]);
        Assert.Equal(-15.9427720595091636, million.LogProbability([200_500, 499_000, 300_500]), 1e-11);
        Assert.Equal(-1609437.91243410037, million.LogProbability([1_000_000, 0, 0]), 1e-8);

        var billion = new Multinomial(1_000_000_000, [2, 5, 3]);
        Assert.Equal(
            -41.2245534258151406, billion.LogProbability([200_050_000, 499_900_000, 300_050_000]), 1e-9);

        // two options that are nearly impossible
        Assert.Equal(-734.342323108306619, new Multinomial(4, [1e-20, 1, 1e-300]).LogProbability([1, 2, 1]), 1e-11);
    }

    [Fact]
    public void Probability_WhenAnOptionHasNoWeight_IsZeroOnceItIsChosen()
    {
        var multinomial = new Multinomial(2, [1, 0, 1]);

        Assert.Equal(0.5, multinomial.Probability([1, 0, 1]), 1e-14);
        Assert.Equal(0, multinomial.Probability([1, 1, 0]));
        Assert.Equal(double.NegativeInfinity, multinomial.LogProbability([1, 1, 0]));
    }

    [Fact]
    public void Members_WhenThereAreNoTrials_AreZeroCountsForSure()
    {
        var multinomial = new Multinomial(0, [1, 3]);

        Assert.Equal(1, multinomial.Probability([0, 0]));
        Assert.Equal([0, 0], multinomial.Sample(new Random(1)));
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCovariance()
    {
        const int Count = 20_000;
        var multinomial = new Multinomial(10, [2, 5, 3]);
        var random = new Random(1);

        var draws = Enumerable.Range(0, Count).Select(_ => multinomial.Sample(random)).ToArray();

        Assert.All(draws, draw => Assert.Equal(10, draw.Sum()));
        AssertMeanAndCovariance(
            multinomial.Mean,
            multinomial.Covariance,
            [.. draws.Select(draw => Vector<double>.Create(3, i => draw[i]))]);
    }

    [Fact]
    public void Constructor_WhenGivenBadArguments_NamesThem()
    {
        Assert.Throws<ArgumentOutOfRangeException>("trials", () => new Multinomial(-1, [1, 1]));
        Assert.Throws<ArgumentException>("weights", () => new Multinomial(3, [1, -1]));
        Assert.Throws<ArgumentException>("weights", () => new Multinomial(3, []));
    }

    [Fact]
    public void LogProbability_WhenTheCountsCannotBeFromTheseTrials_ThrowsArgumentException()
    {
        var multinomial = new Multinomial(3, [1, 1]);

        Assert.Throws<ArgumentException>("counts", () => multinomial.LogProbability([1, 1, 1]));
        Assert.Throws<ArgumentException>("counts", () => multinomial.LogProbability([4, -1]));

        var error = Assert.Throws<ArgumentException>("counts", () => multinomial.LogProbability([1, 1]));
        Assert.StartsWith("counts must add up to the 3 trials, but they add up to 2", error.Message);
    }
}
