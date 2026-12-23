using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class GeneralizedParetoTests
{
    [Fact]
    public void Members_WhenShapeIsOneQuarter_MatchHandWorkedValues()
    {
        // at x = 14, z is 2 and 1 + z / 4 is 3/2. So (2/3)^4 = 16/81 lies above, and the density is (2/3)^5 / 2
        var loss = new GeneralizedPareto(threshold: 10, scale: 2, shape: 0.25);

        Assert.Equal(16 / 81.0, loss.ProbabilityAbove(14), 1e-15);
        Assert.Equal(65 / 81.0, loss.CumulativeProbability(14), 1e-15);
        Assert.Equal(16 / 243.0, loss.Density(14), 1e-15);
        Assert.Equal(Math.Log(16 / 243.0), loss.LogDensity(14), 1e-14);
        Assert.Equal(14, loss.Quantile(65 / 81.0), 1e-13);

        // 10 + 2 / (3/4), and (2 / (3/4))^2 / (1/2)
        Assert.Equal(10 + 8 / 3.0, loss.Mean, 1e-14);
        Assert.Equal(128 / 9.0, loss.Variance, 1e-14);
        Assert.Equal(Math.Sqrt(128 / 9.0), loss.StandardDeviation, 1e-14);
    }

    [Fact]
    public void Quantile_WhenComparedWithSciPy_HasTheSameSign()
    {
        // genpareto(0.5).ppf(0.99) and genpareto(-0.5).ppf(0.99). By hand, (10 - 1) / 0.5 and (1/10 - 1) / -0.5
        Assert.Equal(18, new GeneralizedPareto(0, 1, 0.5).Quantile(0.99), 1e-13);
        Assert.Equal(1.8, new GeneralizedPareto(0, 1, -0.5).Quantile(0.99), 1e-14);
    }

    [Theory]
    [InlineData(1e-300, 0.0067379469990854671, 4.60517018598809048)]
    [InlineData(1e-15, 0.00673794699908555132, 4.60517018598810108)]
    [InlineData(-1e-15, 0.00673794699908538287, 4.60517018598807988)]
    [InlineData(1e-8, 0.00673794784132886655, 4.60517029202605432)]
    [InlineData(1e-3, 0.00682241672741131758, 4.61579027839514151)]
    [InlineData(-1e-3, 0.00665396857883199487, 4.59458264847303667)]
    public void Members_WhenShapeIsCloseToZero_KeepTheirDigits(double shape, double aboveFive, double quantile)
    {
        // from Python's mpmath, with 750 digits
        var pareto = new GeneralizedPareto(0, 1, shape);

        Assert.Equal(aboveFive, pareto.ProbabilityAbove(5), 1e-14 * aboveFive);
        Assert.Equal(quantile, pareto.Quantile(0.99), 1e-14);
    }

    [Fact]
    public void Members_WhenTheShapeHasANameOfItsOwn_MatchThatDistribution()
    {
        AssertSame(new Exponential(0.5), new GeneralizedPareto(threshold: 0, scale: 2, shape: 0));
        AssertSame(new Uniform(3, 5), new GeneralizedPareto(threshold: 3, scale: 2, shape: -1));
        AssertSame(new Pareto(shape: 4, min: 8), new GeneralizedPareto(threshold: 8, scale: 2, shape: 0.25));

        static void AssertSame(IContinuousDistribution expected, IContinuousDistribution actual)
        {
            Assert.Equal(expected.Mean, actual.Mean, 1e-14);
            Assert.Equal(expected.Variance, actual.Variance, 1e-14);
            foreach (var probability in new[] { 0, 1e-10, 0.3, 0.999 })
            {
                var x = expected.Quantile(probability);
                Assert.Equal(x, actual.Quantile(probability), 1e-13 * x);
                Assert.Equal(expected.Density(x), actual.Density(x), 1e-14);
                Assert.Equal(expected.ProbabilityAbove(x), actual.ProbabilityAbove(x), 1e-14);
            }
        }
    }

    [Theory]
    [InlineData(-0.4)]
    [InlineData(1e-9)]
    [InlineData(0.7)]
    public void ProbabilityAbove_WhenTheThresholdIsRaised_IsAnotherGeneralizedPareto(double shape)
    {
        // of the values above 1, the share above x is ((1 + shape * x) / (1 + shape))^(-1 / shape), and the ratio is
        // 1 + shape * (x - 1) / (1 + shape). So the shape stays, and the scale grows from 1 to 1 + shape
        var all = new GeneralizedPareto(threshold: 0, scale: 1, shape);
        var higher = new GeneralizedPareto(threshold: 1, scale: 1 + shape, shape);

        foreach (var x in new[] { 1, 1.5, 2.4 })
        {
            Assert.Equal(all.ProbabilityAbove(x) / all.ProbabilityAbove(1), higher.ProbabilityAbove(x), 1e-14);
        }
    }

    [Fact]
    public void Members_WhenOutsideTheRange_StopAtTheEnds()
    {
        // 1 - x / 2 is 0 at x = 2
        var limited = new GeneralizedPareto(0, 1, -0.5);

        Assert.Equal(0, limited.Quantile(0));
        Assert.Equal(2, limited.Quantile(1));
        Assert.Equal(1, limited.Density(0));
        Assert.Equal(0, limited.Density(-0.1));
        Assert.Equal(0, limited.Density(2.1));
        Assert.Equal(0, limited.CumulativeProbability(-1));
        Assert.Equal(1, limited.ProbabilityAbove(-1));
        Assert.Equal(1, limited.CumulativeProbability(3));
        Assert.Equal(0, limited.ProbabilityAbove(3));

        var exponential = new GeneralizedPareto(0, 1, 0);
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => exponential.Quantile(1));
        Assert.Equal(0, exponential.Density(double.PositiveInfinity));
        Assert.Equal(double.NaN, exponential.Density(double.NaN));
        Assert.Equal(double.NaN, exponential.CumulativeProbability(double.NaN));
    }

    [Theory]
    [InlineData(-0.5, 0)]
    [InlineData(-1, 0.5)] // uniform from 0 to 2
    [InlineData(-2, double.PositiveInfinity)]
    public void Density_WhenXIsTheUpperEnd_DependsOnTheShape(double shape, double expected)
    {
        Assert.Equal(expected, new GeneralizedPareto(threshold: 0, scale: 2, shape).Density(-2 / shape));
    }

    [Theory]
    [InlineData(0.5, 2, double.PositiveInfinity)]
    [InlineData(1, double.PositiveInfinity, double.NaN)]
    public void MeanAndVariance_WhenTheTailIsHeavy_SayWhatIsInfinite(double shape, double mean, double variance)
    {
        var pareto = new GeneralizedPareto(0, 1, shape);

        Assert.Equal(mean, pareto.Mean);
        Assert.Equal(variance, pareto.Variance);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(0.2)]
    [InlineData(-0.3)]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability(double shape)
    {
        const int Count = 100_000;
        var pareto = new GeneralizedPareto(10, 2, shape);

        var draws = pareto.Sample(new Random(1), Count);

        AssertMean(pareto.Mean, draws.Mean(), pareto.Variance, Count);
        AssertComesFrom(pareto, draws);
        Assert.True(double.IsFinite(pareto.Sample(new FixedRandom(FixedRandom.Largest))));
    }

    [Fact]
    public void Fit_WhenComparedWithHighPrecisionValues_Agrees()
    {
        // from mpmath, where the derivatives of the log-likelihood are 0. SciPy's fit with floc=0 agrees to 4 digits
        double[] losses = [0.2, 1.5, 0.4, 3.1, 0.9, 12.0, 2.2, 0.1, 5.5, 0.7];

        var fitted = GeneralizedPareto.Fit(losses, threshold: 0);

        Assert.Equal(0, fitted.Threshold);
        Assert.Equal(1.52446713911883, fitted.Scale, 1e-6);
        Assert.Equal(0.486976888371829, fitted.Shape, 1e-6);
    }

    [Fact]
    public void Fit_WhenThereIsNoFit_SpeaksOfTheValues()
    {
        var below = Assert.Throws<ArgumentException>("values", () => GeneralizedPareto.Fit([3, 1], threshold: 2));
        Assert.StartsWith("values[1] is 1, but must be at least 2", below.Message);
        Assert.Throws<ArgumentOutOfRangeException>("threshold", () => GeneralizedPareto.Fit([3], double.NaN));

        // 1, 2, 3 are more likely the closer the upper end is to 3
        var few = Assert.Throws<CalculationException>(() => GeneralizedPareto.Fit([1, 2, 3], threshold: 0));
        Assert.StartsWith("values have no most likely shape", few.Message);

        var equal = Assert.Throws<CalculationException>(() => GeneralizedPareto.Fit([2, 2], threshold: 2));
        Assert.StartsWith("values are all 2", equal.Message);
    }

    [Fact]
    public void Constructor_WhenASettingHasNoMeaning_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "threshold", () => new GeneralizedPareto(double.PositiveInfinity, 1, 0));
        Assert.Throws<ArgumentOutOfRangeException>("scale", () => new GeneralizedPareto(0, -1, 0));
        Assert.Throws<ArgumentOutOfRangeException>("shape", () => new GeneralizedPareto(0, 1, double.NaN));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsOutOfRange_ThrowsArgumentOutOfRangeException(double probability)
    {
        var pareto = new GeneralizedPareto(0, 1, -0.5);

        Assert.Throws<ArgumentOutOfRangeException>("probability", () => pareto.Quantile(probability));
    }
}
