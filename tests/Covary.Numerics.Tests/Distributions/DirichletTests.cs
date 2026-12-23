using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class DirichletTests
{
    [Fact]
    public void Members_WhenThereAreThreeShares_MatchHandWorkedValues()
    {
        // 7, 3 and 5 of 15 trials, from a uniform prior
        var shares = new Dirichlet([1 + 7, 1 + 3, 1 + 5]);

        // 17! / (7! * 3! * 5!) * 0.5^7 * 0.25^3 * 0.25^5
        Assert.Equal(Math.Log(11.6846466064453125), shares.LogDensity([0.5, 0.25, 0.25]), 1e-13);

        // each variance is mean * (1 - mean) / 19, and each covariance -mean * mean / 19
        AssertClose([8 / 18.0, 4 / 18.0, 6 / 18.0], shares.Mean, 1e-15);
        AssertClose(
            Matrix<double>.From([[80, -32, -48], [-32, 56, -24], [-48, -24, 72]]) / (18 * 18 * 19.0),
            shares.Covariance,
            1e-16);
    }

    [Fact]
    public void Marginal_IsABetaWithTheOtherSharesPutTogether()
    {
        Assert.Equal(new Beta(4, 14), new Dirichlet([8, 4, 6]).Marginal(1));

        // 1 - 1e-20 would round to 1, and the variance to 0
        Assert.Equal(1e-20, new Dirichlet([1, 1e-20]).Covariance[0, 0] * 2, 1e-34);
    }

    [Theory]
    [InlineData(0.3, 4, 0.01)]
    [InlineData(1, 1, 0)]
    [InlineData(1, 1, 0.7)]
    [InlineData(2, 0.5, 1)]
    [InlineData(1e6, 2e6, 0.333)]
    public void LogDensity_WhenThereAreTwoShares_IsThatOfABeta(double a, double b, double x)
    {
        var expected = new Beta(a, b).LogDensity(x);

        Assert.Equal(expected, new Dirichlet([a, b]).LogDensity([x, 1 - x]), 1e-10);
    }

    [Fact]
    public void LogDensity_WhenThereAreFourShares_MatchesHandWorking()
    {
        // 9! / (0! * 1! * 2! * 3!) = 30240, and 0.25^(0 + 1 + 2 + 3) = 1 / 4096
        var dirichlet = new Dirichlet([1, 2, 3, 4]);

        Assert.Equal(Math.Log(30240 / 4096.0), dirichlet.LogDensity([0.25, 0.25, 0.25, 0.25]), 1e-13);
    }

    [Fact]
    public void LogDensity_WhenComparedWithHighPrecisionValues_Agrees()
    {
        // from mpmath, to 60 digits
        Assert.Equal(15.2164113471534147, new Dirichlet([2e6, 5e6, 3e6]).LogDensity([0.2001, 0.4998, 0.3001]), 1e-9);
        Assert.Equal(416.831053712590020, new Dirichlet([1e-10, 2e-10, 1e-3]).LogDensity([1e-200, 0.75, 0.25]), 1e-11);
        Assert.Equal(-564.627693498915027, new Dirichlet([1e-3, 1e4, 2.5]).LogDensity([1e-30, 0.9375, 0.0625]), 1e-10);
    }

    [Fact]
    public void LogDensity_WhenAShareIsZero_DependsOnItsParameter()
    {
        // the uniform density is 1 / area, and the shares x and y with x + y <= 1 have an area of 1/2
        Assert.Equal(Math.Log(2), new Dirichlet([1, 1, 1]).LogDensity([0, 0, 1]), 1e-15);

        Assert.Equal(double.PositiveInfinity, new Dirichlet([0.5, 1, 2]).LogDensity([0, 0.5, 0.5]));
        Assert.Equal(double.NegativeInfinity, new Dirichlet([0.5, 1, 2]).LogDensity([0.5, 0.5, 0]));
        Assert.Equal(double.NaN, new Dirichlet([0.5, 1, 2]).LogDensity([0, 1, 0]));
    }

    [Theory]
    [InlineData(0.2, 0.5)]
    [InlineData(0.6, 0.01)]
    public void LogDensity_OfThePosterior_IsPriorTimesLikelihoodDividedByTheEvidence(double first, double second)
    {
        Vector<double> shares = [first, second, 1 - first - second];
        int[] counts = [7, 3, 5];

        var prior = new Dirichlet([1, 1, 1]).LogDensity(shares);
        var likelihood = new Multinomial(15, shares.AsSpan()).LogProbability(counts);
        var posterior = new Dirichlet([1 + 7, 1 + 3, 1 + 5]).LogDensity(shares);

        // before the trials, a uniform prior makes all counts equally likely, and 15 can be split in
        // 17 * 16 / 2 = 136 ways
        Assert.Equal(Math.Log(1 / 136.0), prior + likelihood - posterior, 1e-13);
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCovariance()
    {
        var dirichlet = new Dirichlet([8, 4, 6]);
        var random = new Random(1);

        var draws = Enumerable.Range(0, 50_000).Select(_ => dirichlet.Sample(random)).ToArray();

        Assert.All(draws, draw => Assert.Equal(1, draw.ToArray().Sum(), 1e-15));
        AssertMeanAndCovariance(dirichlet.Mean, dirichlet.Covariance, draws);
    }

    [Fact]
    public void Sample_WhenTheParametersAreTiny_PicksOneShareEachTime()
    {
        // the variance is then that of a single trial. All the gammas round to 0, and only their logs differ
        const int Count = 20_000;
        var dirichlet = new Dirichlet([2e-6, 5e-6, 3e-6]);
        var random = new Random(1);

        var draws = Enumerable.Range(0, Count).Select(_ => dirichlet.Sample(random)).ToArray();

        AssertShare(0.2, draws.Count(draw => draw[0] > 0.999), Count);
        AssertShare(0.5, draws.Count(draw => draw[1] > 0.999), Count);
        AssertShare(0.3, draws.Count(draw => draw[2] > 0.999), Count);
    }

    [Fact]
    public void Mean_WhenAVectorChangesLater_StaysTheSame()
    {
        Vector<double> parameters = [1, 3];
        var dirichlet = new Dirichlet(parameters);

        parameters.AsWritableSpan()[0] = 100;
        dirichlet.Mean.AsWritableSpan()[0] = 100;

        Assert.Equal(0.25, dirichlet.Mean[0]);
    }

    [Fact]
    public void Constructor_WhenTheParametersAreNotValid_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>("parameters", () => new Dirichlet([1]));
        Assert.Throws<ArgumentException>("parameters", () => new Dirichlet([1, 0]));
        Assert.Throws<ArgumentException>("parameters", () => new Dirichlet([1, double.NaN]));
    }

    [Fact]
    public void LogDensity_WhenTheSharesAreNotValid_ThrowsArgumentException()
    {
        var dirichlet = new Dirichlet([1, 1]);

        Assert.Throws<ArgumentException>("shares", () => dirichlet.LogDensity([1]));
        Assert.Throws<ArgumentException>("shares", () => dirichlet.LogDensity([1.5, -0.5]));
        Assert.Throws<ArgumentException>("shares", () => dirichlet.LogDensity([double.NaN, 0.5]));

        var percentages = Assert.Throws<ArgumentException>("shares", () => dirichlet.LogDensity([40, 60]));
        Assert.StartsWith("shares must add up to 1, but they add up to 100", percentages.Message);
    }

    [Fact]
    public void Marginal_WhenThereIsNoSuchShare_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("index", () => new Dirichlet([1, 1]).Marginal(-1));
        Assert.Throws<ArgumentOutOfRangeException>("index", () => new Dirichlet([1, 1]).Marginal(2));
    }
}
