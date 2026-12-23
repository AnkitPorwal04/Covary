using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class NegativeBinomialTests
{
    [Fact]
    public void Members_WhenWaitingForTwoHeads_MatchHandWorkedValues()
    {
        var tails = NegativeBinomial.CountingFailures(successes: 2, successProbability: 0.5);

        // two tails before the second head: HTTH, THTH or TTHH, each with probability 1/16
        Assert.Equal(1 / 4.0, tails.Probability(0), 1e-15);
        Assert.Equal(3 / 16.0, tails.Probability(2), 1e-15);
        Assert.Equal(Math.Log(3 / 16.0), tails.LogProbability(2), 1e-14);

        // 1/4 + 2/8 + 3/16
        Assert.Equal(11 / 16.0, tails.CumulativeProbability(2), 1e-15);
        Assert.Equal(5 / 16.0, tails.ProbabilityAbove(2), 1e-15);
        Assert.Equal(2, tails.Quantile(0.6));

        Assert.Equal(2, tails.Mean);
        Assert.Equal(4, tails.Variance);
        Assert.Equal(2, tails.StandardDeviation);
    }

    [Fact]
    public void Members_WhenThereIsOneSuccess_CountOneLessThanAGeometric()
    {
        var failures = NegativeBinomial.CountingFailures(1, 0.3);
        var trials = Geometric.CountingTrials(0.3);

        Assert.Equal(trials.Mean - 1, failures.Mean, 1e-14);
        Assert.Equal(trials.Variance, failures.Variance, 1e-14);
        for (var k = 0; k < 50; k++)
        {
            Assert.Equal(trials.Probability(k + 1), failures.Probability(k), 1e-13 * failures.Probability(k));
            Assert.Equal(trials.ProbabilityAbove(k + 1), failures.ProbabilityAbove(k), 1e-13 * failures.Probability(k));
        }
    }

    [Fact]
    public void CumulativeProbability_WhenSuccessesAreWhole_CountsSuccessesInABinomial()
    {
        // at most 6 failures before success 3 means at least 3 successes in the first 9 trials
        var failures = NegativeBinomial.CountingFailures(3, 0.2);

        Assert.Equal(new Binomial(9, 0.2).ProbabilityAbove(2), failures.CumulativeProbability(6), 1e-14);
    }

    [Fact]
    public void Members_WhenSuccessesAreNotWhole_MatchHighPrecisionValues()
    {
        // from mpmath, to 40 digits
        var counts = NegativeBinomial.CountingFailures(2.5, 0.25);

        Assert.Equal(0.0892210006713867188, counts.Probability(4), 1e-15);
        Assert.Equal(0.342486381530761719, counts.CumulativeProbability(4), 1e-14);
        Assert.Equal(2.13332896520041282e-23, counts.ProbabilityAbove(200), 1e-35);
        Assert.Equal(-2866.75544524561647, counts.LogProbability(10_000), 1e-10);
    }

    [Fact]
    public void Constructor_WhenSettingsComeFromAMeanAndAVariance_GivesThemBack()
    {
        // the formulas in the remarks, for a mean of 4 accidents a year and a variance of 10
        var accidents = NegativeBinomial.CountingFailures(successes: 4 * 4 / (10.0 - 4), successProbability: 4 / 10.0);

        Assert.Equal(4, accidents.Mean, 1e-14);
        Assert.Equal(10, accidents.Variance, 1e-13);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    [InlineData(20)]
    public void Probability_WhenARateIsUncertain_AveragesThePoissonOverAGamma(int calls)
    {
        // 19 calls in 6 hours: how many come in the next 2? Average over the rates that they leave possible
        var rate = new Gamma(shape: 19, rate: 6);
        var average = Integral.Between(r => new Poisson(2 * r).Probability(calls) * rate.Density(r), 0, 20);

        // a call from the 6 + 2 hours falls in the first 6 with a probability of 6 / 8. Call that a success, and count
        // the others until there are 19 successes
        var next = NegativeBinomial.CountingFailures(successes: 19, successProbability: 6 / 8.0);
        Assert.Equal(average, next.Probability(calls), 1e-9 * average);
    }

    [Fact]
    public void Probability_WhenNearlyEveryTrialSucceeds_TendsToAPoisson()
    {
        // many successes with rare failures: the variance is only 1.000003 times the mean of 3
        var failures = NegativeBinomial.CountingFailures(1_000_000, 1 / 1.000003);
        var poisson = new Poisson(3);

        for (var k = 0; k <= 10; k++)
        {
            Assert.Equal(poisson.Probability(k), failures.Probability(k), 1e-5);
        }
    }

    [Fact]
    public void Members_WhenSuccessIsCertain_AlwaysCountZero()
    {
        var certain = NegativeBinomial.CountingFailures(3, 1);

        Assert.Equal(1, certain.Probability(0));
        Assert.Equal(0, certain.Probability(1));
        Assert.Equal(1, certain.CumulativeProbability(0));
        Assert.Equal(0, certain.ProbabilityAbove(0));
        Assert.Equal(0, certain.Mean);
        Assert.Equal(0, certain.Quantile(0.999));
        Assert.Equal(0, certain.Sample(new Random(1)));
    }

    [Fact]
    public void Probability_WhenValueIsNegative_IsZero()
    {
        var failures = NegativeBinomial.CountingFailures(3, 0.5);

        Assert.Equal(0, failures.Probability(-1));
        Assert.Equal(double.NegativeInfinity, failures.LogProbability(-1));
        Assert.Equal(0, failures.CumulativeProbability(-1));
        Assert.Equal(1, failures.ProbabilityAbove(-1));
        Assert.Equal(0, failures.Quantile(0));
    }

    [Theory]
    [InlineData(3, 0.4)]
    [InlineData(0.5, 0.1)]
    public void Sample_WhenDrawnManyTimes_MatchesTheProbabilities(double successes, double probability)
    {
        const int Count = 100_000;
        var failures = NegativeBinomial.CountingFailures(successes, probability);

        var draws = failures.Sample(new Random(1), Count);

        AssertMean(failures.Mean, draws.Average(), failures.Variance, Count);
        for (var k = 0; k <= 5; k++)
        {
            AssertShare(failures.Probability(k), draws.Count(draw => draw == k), Count);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(double.NaN)]
    [InlineData(2_000_000)] // a mean of 2 million
    public void CountingFailures_WhenSuccessesAreInvalid_ThrowsArgumentOutOfRangeException(double successes)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "successes", () => NegativeBinomial.CountingFailures(successes, 0.5));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void CountingFailures_WhenProbabilityIsInvalid_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "successProbability", () => NegativeBinomial.CountingFailures(3, probability));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "probability", () => NegativeBinomial.CountingFailures(3, 0.5).Quantile(probability));
    }
}
