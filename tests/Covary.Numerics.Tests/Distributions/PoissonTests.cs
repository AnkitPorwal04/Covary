using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class PoissonTests
{
    [Fact]
    public void Members_WhenMeanIsThree_MatchHandWorkedValues()
    {
        var poisson = new Poisson(3);
        var none = Math.Exp(-3);

        // 3^0 / 0! = 1, 3^1 / 1! = 3 and 3^2 / 2! = 9/2, each times exp(-3)
        Assert.Equal(none, poisson.Probability(0), 1e-15);
        Assert.Equal(3 * none, poisson.Probability(1), 1e-15);
        Assert.Equal(4.5 * none, poisson.Probability(2), 1e-15);
        Assert.Equal((1 + 3 + 4.5) * none, poisson.CumulativeProbability(2), 1e-15);
        Assert.Equal(1 - (1 + 3 + 4.5) * none, poisson.ProbabilityAbove(2), 1e-14);

        Assert.Equal(3, poisson.Mean);
        Assert.Equal(3, poisson.Variance);
        Assert.Equal(Math.Sqrt(3), poisson.StandardDeviation);
    }

    [Fact]
    public void Fit_WhenGivenWorkedExamples_IsTheAverage()
    {
        Assert.Equal(new Poisson(2), Poisson.Fit([0, 1, 5]));
        Assert.Equal(new Poisson(0), Poisson.Fit([0, 0]));

        var negative = Assert.Throws<ArgumentException>("counts", () => Poisson.Fit([1, -2]));
        Assert.StartsWith("counts[1] is -2, but must be at least 0", negative.Message);
        Assert.StartsWith("counts are 2000000000 on average",
            Assert.Throws<CalculationException>(() => Poisson.Fit([2_000_000_000])).Message);
    }

    [Fact]
    public void Probability_WhenNoEventsFit_IsTheChanceThatTheFirstWaitIsLonger()
    {
        // at 2 events an hour, 1.5 hours have 3 on average. Seeing none means that the first wait is over 1.5 hours
        var waitIsLonger = new Exponential(2).ProbabilityAbove(1.5);

        Assert.Equal(waitIsLonger, new Poisson(3).Probability(0), 1e-15);
    }

    [Theory]
    [InlineData(1000, 1000, 0.0126146113487214997)]
    [InlineData(1000, 1200, 7.99264284884357080e-11)]
    [InlineData(1_000_000, 1_000_000, 0.000398942247156244030)]
    [InlineData(1e9, 1_000_000_000, 0.000012615662609049495)]
    [InlineData(1e9, 1_000_300_000, 3.62699768019390901e-25)]
    public void Probability_WhenMeanIsLarge_MatchesHighPrecisionValues(double mean, int value, double expected)
    {
        // expected values are exp(value * log(mean) - mean - log(value!)) to 40 digits, from Python's mpmath
        Assert.Equal(expected, new Poisson(mean).Probability(value), 1e-13 * expected);
    }

    [Theory]
    [InlineData(1000, 700, 6.93300990172641477e-24)]
    [InlineData(1000, 1000, 0.508409367168505991)]
    [InlineData(1e9, 999_800_000, 1.26825492714909673e-10)]
    [InlineData(1e9, 1_000_000_000, 0.500008410441738993)]
    public void CumulativeProbability_WhenMeanIsLarge_MatchesHighPrecisionValues(
        double mean, int value, double expected)
    {
        // expected values are the regularised upper incomplete gamma function Q(value + 1, mean), from Python's mpmath
        Assert.Equal(expected, new Poisson(mean).CumulativeProbability(value), 1e-13 * expected);
    }

    [Theory]
    [InlineData(3, 40, 5.84499880109624646e-32)]
    [InlineData(1000, 1200, 3.88493957098792368e-10)]
    [InlineData(1000, 900, 0.999302232672203693)]
    [InlineData(1e-20, 0, 1e-20)]
    [InlineData(1e9, 1_000_200_000, 1.27137526582898551e-10)]
    public void ProbabilityAbove_WhenComparedWithHighPrecisionValues_KeepsItsDigits(
        double mean, int value, double expected)
    {
        // expected values are the regularised lower incomplete gamma function P(value + 1, mean), from Python's mpmath
        Assert.Equal(expected, new Poisson(mean).ProbabilityAbove(value), 1e-13 * expected);
    }

    [Fact]
    public void LogProbability_WhenGivenWorkedExamples_ReturnsExpectedValues()
    {
        var poisson = new Poisson(3);

        // the log of exp(-3) * 3^2 / 2!
        Assert.Equal(-3 + Math.Log(4.5), poisson.LogProbability(2), 1e-14);
        Assert.Equal(double.NegativeInfinity, poisson.LogProbability(-1));

        // expected value is -3 + 1000 * log(3) - log(1000!) to 40 digits, from Python's mpmath
        Assert.Equal(0, poisson.Probability(1000));
        Assert.Equal(-4816.5158898200537, poisson.LogProbability(1000), 1e-14 * 4817);
    }

    [Fact]
    public void Quantile_WhenMeanIsThree_MatchesHandWorkedValues()
    {
        var poisson = new Poisson(3);

        // up to 2 events have a probability of (1 + 3 + 4.5) * exp(-3) = 0.42, and the 4.5 for a third make it 0.65
        Assert.Equal(0, poisson.Quantile(0));
        Assert.Equal(2, poisson.Quantile(0.42));
        Assert.Equal(3, poisson.Quantile(0.43));
        Assert.Equal(3, poisson.Quantile(0.64));
        Assert.Equal(4, poisson.Quantile(0.65));
    }

    [Theory]
    [InlineData(1000, 1e-10, 806)]
    [InlineData(1000, 0.025, 938)]
    [InlineData(1000, 0.5, 1000)]
    [InlineData(1000, 0.975, 1062)]
    [InlineData(100_000, 1 - 1e-10, 102_018)]
    [InlineData(1_000_000, 1 - 1e-8, 1_005_617)]
    [InlineData(1e9, 0.025, 999_938_021)]
    [InlineData(1e9, 1 - 1e-10, 1_000_201_170)]
    public void Quantile_WhenMeanIsLarge_MatchesHighPrecisionValues(double mean, double probability, int expected)
    {
        // expected values come from adding up the exact probabilities to 40 digits in Python's mpmath, and for 1e9 from
        // the integral that equals such a sum
        Assert.Equal(expected, new Poisson(mean).Quantile(probability));
    }

    [Fact]
    public void ProbabilityAndCumulativeProbability_WhenOutsideTheLikelyRange_AreZeroOrOne()
    {
        var poisson = new Poisson(3);

        Assert.Equal(0, poisson.Probability(-1));
        Assert.Equal(0, poisson.CumulativeProbability(-1));
        Assert.Equal(1, poisson.ProbabilityAbove(-1));
        Assert.Equal(0, poisson.ProbabilityAbove(int.MaxValue));

        Assert.Equal(0, poisson.Probability(int.MaxValue));
        Assert.Equal(1, poisson.CumulativeProbability(int.MaxValue), 1e-14);
    }

    [Fact]
    public void CumulativeProbability_WhenRoundingAddsUp_IsNeverAboveOne()
    {
        for (var mean = 1; mean <= 100; mean++)
        {
            Assert.InRange(new Poisson(mean).CumulativeProbability(1000), 1 - 1e-12, 1);
        }
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesThePoissonProbabilities()
    {
        const int Count = 100_000;
        var poisson = new Poisson(3);
        var random = new Random(1);

        var draws = poisson.Sample(random, Count);

        AssertMean(3, draws.Average(), variance: 3, Count);

        // for the shape, each count should turn up as often as its probability exp(-3) * 3^k / k! says
        var expected = Math.Exp(-3);
        for (var k = 0; k <= 8; k++)
        {
            if (k > 0) expected *= 3.0 / k;

            AssertShare(expected, draws.Count(draw => draw == k), Count);
        }
    }

    [Fact]
    public void Sample_WhenExpOfMinusTheMeanIsZero_StillCentersOnTheMean()
    {
        // exp(-10,000) is 0 as a double, which breaks samplers that multiply uniform numbers until they pass it
        const int Count = 1000;
        var poisson = new Poisson(10_000);
        var random = new Random(1);

        var mean = Enumerable.Range(0, Count).Average(_ => poisson.Sample(random));

        AssertMean(10_000, mean, variance: 10_000, Count);
    }

    [Fact]
    public void Sample_WhenMeanIsAboveAMillion_ThrowsCalculationException()
    {
        // counting a billion events would take half a minute
        var error = Assert.Throws<CalculationException>(() => new Poisson(1e9).Sample(new Random(1)));

        Assert.StartsWith("The mean is 1000000000, but a draw counts every event", error.Message);
        Assert.InRange(new Poisson(1_000_000).Sample(new Random(1)), 990_000, 1_010_000);
    }

    [Fact]
    public void Members_WhenMeanIsZero_AlwaysCountZero()
    {
        var poisson = new Poisson(0);

        Assert.Equal(1, poisson.Probability(0));
        Assert.Equal(0, poisson.Probability(1));
        Assert.Equal(1, poisson.CumulativeProbability(1));
        Assert.Equal(0, poisson.LogProbability(0));
        Assert.Equal(double.NegativeInfinity, poisson.LogProbability(1));
        Assert.Equal(0, poisson.Quantile(0.999));

        // a first wait of 0, the shortest there is, must not count as an event
        Assert.Equal(0, poisson.Sample(new ZeroFirstRandom()));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new Poisson(3).Quantile(probability));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(1_000_000_001)]
    [InlineData(double.NaN)]
    public void Constructor_WhenMeanIsNegativeOrTooLarge_ThrowsArgumentOutOfRangeException(double mean)
    {
        Assert.Throws<ArgumentOutOfRangeException>("mean", () => new Poisson(mean));
    }

    /// <summary>Returns 0, the smallest value NextDouble can give, and then 0.5 every time.</summary>
    private sealed class ZeroFirstRandom : Random
    {
        private double _next;

        public override double NextDouble()
        {
            var value = _next;
            _next = 0.5;

            return value;
        }
    }
}
