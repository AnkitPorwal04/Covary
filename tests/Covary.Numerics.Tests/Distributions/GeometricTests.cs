using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.QuantileAssertions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class GeometricTests
{
    [Fact]
    public void Members_WhenWaitingForASix_MatchHandWorkedValues()
    {
        var rolls = Geometric.CountingTrials(1 / 6.0);

        // the third roll is the first 6 when two rolls miss and one hits: 5/6 * 5/6 * 1/6 = 25/216
        Assert.Equal(1 / 6.0, rolls.Probability(1), 1e-16);
        Assert.Equal(25 / 216.0, rolls.Probability(3), 1e-15);
        Assert.Equal(Math.Log(25 / 216.0), rolls.LogProbability(3), 1e-14);

        // more than 3 rolls means 3 misses, (5/6)^3 = 125/216
        Assert.Equal(125 / 216.0, rolls.ProbabilityAbove(3), 1e-15);
        Assert.Equal(91 / 216.0, rolls.CumulativeProbability(3), 1e-15);

        Assert.Equal(6, rolls.Mean, 1e-14);
        Assert.Equal(30, rolls.Variance, 1e-13); // 5/6 * 6^2
        Assert.Equal(Math.Sqrt(30), rolls.StandardDeviation, 1e-14);

        // (5/6)^16 = 0.054 and (5/6)^17 = 0.045
        Assert.Equal(17, rolls.Quantile(0.95));
    }

    [Fact]
    public void Fit_WhenGivenWorkedExamples_IsTheShareOfTrialsThatSucceeded()
    {
        // 3 successes in 1 + 2 + 9 = 12 trials
        Assert.Equal(Geometric.CountingTrials(0.25), Geometric.Fit([1, 2, 9]));
        Assert.Equal(Geometric.CountingTrials(1), Geometric.Fit([1, 1]));

        var none = Assert.Throws<ArgumentException>("trials", () => Geometric.Fit([1, 0]));
        Assert.StartsWith("trials has a 0", none.Message);
        Assert.Throws<ArgumentException>("trials", () => Geometric.Fit([5, -1]));
        Assert.StartsWith("trials are 60000000 on average",
            Assert.Throws<CalculationException>(() => Geometric.Fit([60_000_000])).Message);
    }

    [Fact]
    public void Probabilities_WhenSuccessIsRare_KeepTheirDigits()
    {
        // from mpmath, to 40 digits. 1 - 1e-6 is rounded, and a power of 20 million would grow that error
        var rare = Geometric.CountingTrials(1e-6);

        Assert.Equal(4.99999000000999977e-6, rare.CumulativeProbability(5), 1e-20);
        Assert.Equal(2.06113301099165175e-9, rare.ProbabilityAbove(20_000_000), 1e-22);
    }

    [Fact]
    public void Quantile_WhenGivenEveryCumulativeProbability_IsExact()
    {
        var coin = Geometric.CountingTrials(0.5);

        AssertExactAtEveryStep(coin.CumulativeProbability, coin.Quantile, first: 1, last: 30);
    }

    [Fact]
    public void Members_WhenSuccessIsCertain_AlwaysCountOneTrial()
    {
        var certain = Geometric.CountingTrials(1);

        Assert.Equal(1, certain.Probability(1));
        Assert.Equal(0, certain.Probability(2));
        Assert.Equal(1, certain.CumulativeProbability(1));
        Assert.Equal(0, certain.ProbabilityAbove(1));
        Assert.Equal(1, certain.Mean);
        Assert.Equal(0, certain.Variance);
        Assert.Equal(1, certain.Quantile(0.999));
        Assert.Equal(1, certain.Sample(new Random(1)));
    }

    [Fact]
    public void Probability_WhenThereAreNoTrials_IsZero()
    {
        var coin = Geometric.CountingTrials(0.5);

        Assert.Equal(0, coin.Probability(0));
        Assert.Equal(double.NegativeInfinity, coin.LogProbability(-1));
        Assert.Equal(0, coin.CumulativeProbability(0));
        Assert.Equal(1, coin.ProbabilityAbove(0));
        Assert.Equal(1, coin.Quantile(0));
    }

    [Theory]
    [InlineData(0.3)]
    [InlineData(0.9)]
    public void Sample_WhenDrawnManyTimes_MatchesTheProbabilities(double probability)
    {
        const int Count = 100_000;
        var trials = Geometric.CountingTrials(probability);

        var draws = trials.Sample(new Random(1), Count);

        AssertMean(1 / probability, draws.Average(), trials.Variance, Count);
        for (var k = 1; k <= 5; k++)
        {
            AssertShare(trials.Probability(k), draws.Count(draw => draw == k), Count);
        }
    }

    [Fact]
    public void SampleAndQuantile_WhenSuccessIsAsRareAsAllowed_FitInAnInt()
    {
        var rarest = Geometric.CountingTrials(2e-8);

        Assert.InRange(rarest.Sample(new FixedRandom(FixedRandom.Largest)), 1_800_000_000, int.MaxValue);
        Assert.InRange(rarest.Quantile(FixedRandom.Largest), 1_700_000_000, int.MaxValue);
        Assert.Equal(1, rarest.Sample(new FixedRandom(0)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1e-8)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void CountingTrials_WhenProbabilityIsTooSmallOrAboveOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("successProbability", () => Geometric.CountingTrials(probability));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "probability", () => Geometric.CountingTrials(0.5).Quantile(probability));
    }
}
