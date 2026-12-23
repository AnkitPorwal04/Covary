using Covary.Numerics.Distributions;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class ChiSquaredTests
{
    [Fact]
    public void Members_WhenTwoDegreesOfFreedom_MatchAnExponential()
    {
        // the squared distance of a random point (z1, z2) from the centre is above x with probability exp(-x / 2)
        var chiSquared = new ChiSquared(2);
        var exponential = new Exponential(0.5);

        Assert.Equal(2, chiSquared.Mean);
        Assert.Equal(4, chiSquared.Variance);
        Assert.Equal(2, chiSquared.StandardDeviation);
        foreach (var x in new[] { 0, 0.1, 1, 5, 60 })
        {
            Assert.Equal(exponential.Density(x), chiSquared.Density(x), 1e-14);
            Assert.Equal(Math.Log(0.5) - x / 2, chiSquared.LogDensity(x), 1e-13);
            Assert.Equal(exponential.CumulativeProbability(x), chiSquared.CumulativeProbability(x), 1e-14);
            Assert.Equal(exponential.ProbabilityAbove(x), chiSquared.ProbabilityAbove(x), 1e-14);
        }

        // exp(-x / 2) = 0.05 at x = -2 * log(0.05) = 5.99
        Assert.Equal(-2 * Math.Log(0.05), chiSquared.Quantile(0.95), 1e-13);
    }

    [Theory]
    [InlineData(0.1)]
    [InlineData(1)]
    [InlineData(1.96)]
    [InlineData(10)]
    public void ProbabilityAbove_WhenOneDegreeOfFreedom_IsBothTailsOfANormal(double z)
    {
        // the square of a standard normal is above z^2 when it is above z or below -z
        var bothTails = 2 * Normal.FromStandardDeviation(0, 1).ProbabilityAbove(z);

        Assert.Equal(bothTails, new ChiSquared(1).ProbabilityAbove(z * z), 1e-13 * bothTails);
    }

    [Theory]
    [InlineData(1, 0.95, 3.84145882069412596)]
    [InlineData(5, 0.95, 11.0704976935163542)]
    [InlineData(10, 0.025, 3.24697278023684108)]
    [InlineData(10, 0.99, 23.2092511589543597)]
    [InlineData(100, 0.95, 124.342113404004082)]
    public void Quantile_WhenComparedWithATable_Agrees(double degrees, double probability, double expected)
    {
        // the numbers in the table at the back of a statistics book, with more digits, from mpmath
        Assert.Equal(expected, new ChiSquared(degrees).Quantile(probability), 1e-13 * expected);
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesSumsOfSquares()
    {
        const int Count = 100_000;
        var chiSquared = new ChiSquared(3);

        var draws = chiSquared.Sample(new Random(1), Count);

        var x = chiSquared.Quantile(0.95);
        AssertMean(3, draws.Average(), variance: 6, Count);
        AssertShare(0.95, draws.Count(draw => draw <= x), Count);

        // the same from the definition
        var normals = Normal.FromStandardDeviation(0, 1).Sample(new Random(2), 3 * Count);
        var sums = normals.Chunk(3).Select(z => z.Sum(value => value * value));
        AssertShare(0.95, sums.Count(sum => sum <= x), Count);
    }

    [Fact]
    public void DensityAndProbabilities_WhenOutsideTheRange_StopAtTheEnds()
    {
        var chiSquared = new ChiSquared(3);

        Assert.Equal(0, chiSquared.Density(-1));
        Assert.Equal(double.NegativeInfinity, chiSquared.LogDensity(-1));
        Assert.Equal(0, chiSquared.CumulativeProbability(-1));
        Assert.Equal(1, chiSquared.ProbabilityAbove(-1));
        Assert.Equal(0, chiSquared.Quantile(0));
        Assert.Equal(double.NaN, chiSquared.LogDensity(double.NaN));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsNotFromZeroToBelowOne_ThrowsArgumentOutOfRangeException(double probability)
    {
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => new ChiSquared(3).Quantile(probability));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenDegreesOfFreedomAreNotAboveZeroOrNotFinite_ThrowsArgumentOutOfRangeException(
        double degrees)
    {
        Assert.Throws<ArgumentOutOfRangeException>("degreesOfFreedom", () => new ChiSquared(degrees));
    }
}
