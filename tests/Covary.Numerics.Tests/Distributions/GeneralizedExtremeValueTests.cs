using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class GeneralizedExtremeValueTests
{
    [Fact]
    public void Members_WhenShapeIsZero_MatchHandWorkedValues()
    {
        // a Gumbel distribution. At x = 3, z is 0 and t is exp(-0) = 1
        var gumbel = new GeneralizedExtremeValue(location: 3, scale: 2, shape: 0);

        Assert.Equal(1 / Math.E, gumbel.CumulativeProbability(3), 1e-15);
        Assert.Equal(1 - 1 / Math.E, gumbel.ProbabilityAbove(3), 1e-15);
        Assert.Equal(1 / (2 * Math.E), gumbel.Density(3), 1e-15);
        Assert.Equal(-1 - Math.Log(2), gumbel.LogDensity(3), 1e-15);
        Assert.Equal(3, gumbel.Quantile(1 / Math.E), 1e-14);

        // Euler's constant, and pi^2 / 6 * scale^2
        Assert.Equal(3 + 2 * 0.57721566490153286, gumbel.Mean, 1e-14);
        Assert.Equal(Math.PI * Math.PI / 6 * 4, gumbel.Variance, 1e-11);
        Assert.Equal(Math.PI / Math.Sqrt(6) * 2, gumbel.StandardDeviation, 1e-11);
    }

    [Fact]
    public void Members_WhenShapeIsOneHalfOrMinusOneHalf_MatchHandWorkedValues()
    {
        // at x = 2, t = (1 + 2 / 2)^(-2) = 1/4
        var heavy = new GeneralizedExtremeValue(location: 0, scale: 1, shape: 0.5);
        Assert.Equal(Math.Exp(-0.25), heavy.CumulativeProbability(2), 1e-15);
        Assert.Equal(Math.Exp(-0.25) / 8, heavy.Density(2), 1e-15);

        // at x = 1, t = (1 - 1 / 2)^2 = 1/4
        var limited = new GeneralizedExtremeValue(location: 0, scale: 1, shape: -0.5);
        Assert.Equal(Math.Exp(-0.25), limited.CumulativeProbability(1), 1e-15);
        Assert.Equal(Math.Exp(-0.25) / 2, limited.Density(1), 1e-15);

        // gamma(1/2) = root(pi), gamma(3/2) = root(pi) / 2 and gamma(2) = 1
        Assert.Equal((Math.Sqrt(Math.PI) - 1) / 0.5, heavy.Mean, 1e-13);
        Assert.Equal((Math.Sqrt(Math.PI) / 2 - 1) / -0.5, limited.Mean, 1e-13);
        Assert.Equal((1 - Math.PI / 4) / 0.25, limited.Variance, 1e-13);
    }

    [Fact]
    public void Quantile_WhenComparedWithSciPy_HasTheOppositeSign()
    {
        // genextreme(-0.5).ppf(0.99) and genextreme(0.5).ppf(0.99) in SciPy 1.18
        Assert.Equal(17.949853380255412, new GeneralizedExtremeValue(0, 1, 0.5).Quantile(0.99), 1e-13);
        Assert.Equal(1.7994972733003218, new GeneralizedExtremeValue(0, 1, -0.5).Quantile(0.99), 1e-14);
    }

    [Theory]
    [InlineData(5e-324, 0.0067152979321585104, 4.60014922677657911, 0.577215664901532861, 1.64493406684822644)]
    [InlineData(1e-300, 0.0067152979321585104, 4.60014922677657911, 0.577215664901532861, 1.64493406684822644)]
    [InlineData(1e-160, 0.0067152979321585104, 4.60014922677657911, 0.577215664901532861, 1.64493406684822644)]
    [InlineData(1e-15, 0.00671529793215859406, 4.60014922677658969, 0.57721566490153385, 1.64493406684823074)]
    [InlineData(-1e-15, 0.00671529793215842674, 4.60014922677656852, 0.577215664901531872, 1.64493406684822213)]
    [InlineData(1e-8, 0.00671529876874599414, 4.60014933258344527, 0.577215674792092905, 1.64493410987899989)]
    [InlineData(1e-3, 0.00679919687758195507, 4.61074615615209004, 0.57820562935864799, 1.64924888900516896)]
    [InlineData(-1e-3, 0.00663187994941073088, 4.58958474592647528, 0.576227515404533885, 1.64064268148499107)]
    [InlineData(0.0199, 0.0084730802366080066, 4.81727962446534282, 0.597265143765703834, 1.73542440413838205)]
    [InlineData(0.0201, 0.00849166668086206765, 4.81953014580191896, 0.597470456861836235, 1.73638552332685784)]
    public void Members_WhenShapeIsCloseToZero_KeepTheirDigits(
        double shape, double aboveFive, double quantile, double mean, double variance)
    {
        // from Python's mpmath, with 750 digits, because the formulas have 0 / 0 at a shape of 0
        var extreme = new GeneralizedExtremeValue(0, 1, shape);

        Assert.Equal(aboveFive, extreme.ProbabilityAbove(5), 1e-14 * aboveFive);
        Assert.Equal(quantile, extreme.Quantile(0.99), 1e-14);
        Assert.Equal(mean, extreme.Mean, 1e-12);
        Assert.Equal(variance, extreme.Variance, 1e-10);
    }

    [Theory]
    [InlineData(-0.4)]
    [InlineData(0)]
    [InlineData(0.7)]
    public void CumulativeProbability_OfTheLargestOfTen_IsAnotherGeneralizedExtremeValue(double shape)
    {
        // the largest of 10 is x or less when all 10 are, with probability p^10. That makes t = (1 + shape * x)^(-1 /
        // shape) ten times as large, so 1 + shape * x is 10^shape times as large, and the shape stays
        var scale = Math.Pow(10, shape);
        var location = shape == 0 ? Math.Log(10) : (scale - 1) / shape;
        var one = new GeneralizedExtremeValue(0, 1, shape);
        var largest = new GeneralizedExtremeValue(location, scale, shape);

        foreach (var x in new[] { -1, 0, 1, 2.4, 10 })
        {
            Assert.Equal(Math.Pow(one.CumulativeProbability(x), 10), largest.CumulativeProbability(x), 1e-14);
        }
    }

    [Fact]
    public void Members_WhenTheRangeHasAnEnd_StopThere()
    {
        // 1 + shape * x is 0 at x = -2 for a shape of 0.5, and at x = 2 for -0.5
        var heavy = new GeneralizedExtremeValue(0, 1, 0.5);
        Assert.Equal(-2, heavy.Quantile(0));
        Assert.Equal(0, heavy.CumulativeProbability(-3));
        Assert.Equal(1, heavy.ProbabilityAbove(-3));
        Assert.Equal(0, heavy.Density(-2));
        Assert.Equal(double.NegativeInfinity, heavy.LogDensity(-3));
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => heavy.Quantile(1));

        var limited = new GeneralizedExtremeValue(0, 1, -0.5);
        Assert.Equal(2, limited.Quantile(1));
        Assert.Equal(1, limited.CumulativeProbability(3));
        Assert.Equal(0, limited.ProbabilityAbove(3));
        Assert.Equal(0, limited.Density(2));
        Assert.Equal(double.NegativeInfinity, limited.LogDensity(3));
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => limited.Quantile(0));

        var gumbel = new GeneralizedExtremeValue(0, 1, 0);
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => gumbel.Quantile(0));
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => gumbel.Quantile(1));
    }

    [Theory]
    [InlineData(-0.5, 0)]
    [InlineData(-1, 0.5)] // t^0 / scale
    [InlineData(-2, double.PositiveInfinity)]
    public void Density_WhenXIsTheUpperEnd_DependsOnTheShape(double shape, double expected)
    {
        var limited = new GeneralizedExtremeValue(location: 0, scale: 2, shape);

        Assert.Equal(expected, limited.Density(-2 / shape));
        Assert.Equal(0, limited.Density(-2 / shape + 1));
    }

    [Theory]
    [InlineData(0.3)]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    public void Members_WhenXIsInfiniteOrNaN_ReturnTheLimitOrNaN(double shape)
    {
        var extreme = new GeneralizedExtremeValue(5, 2, shape);

        Assert.Equal(0, extreme.Density(double.NegativeInfinity));
        Assert.Equal(0, extreme.Density(double.PositiveInfinity));
        Assert.Equal(double.NaN, extreme.Density(double.NaN));
        Assert.Equal(double.NaN, extreme.CumulativeProbability(double.NaN));
    }

    [Theory]
    [InlineData(0.5, false, true)]
    [InlineData(0.9, false, true)]
    [InlineData(1, true, false)]
    public void MeanAndVariance_WhenTheTailIsHeavy_SayWhatIsInfinite(double shape, bool noMean, bool infiniteVariance)
    {
        var extreme = new GeneralizedExtremeValue(0, 1, shape);

        Assert.Equal(noMean, double.IsPositiveInfinity(extreme.Mean));
        Assert.Equal(infiniteVariance ? double.PositiveInfinity : double.NaN, extreme.Variance);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(0.2)]
    [InlineData(-0.3)]
    public void Sample_WhenDrawnManyTimes_MatchesMeanAndCumulativeProbability(double shape)
    {
        const int Count = 100_000;
        var extreme = new GeneralizedExtremeValue(10, 2, shape);

        var draws = extreme.Sample(new Random(1), Count);

        AssertMean(extreme.Mean, draws.Mean(), extreme.Variance, Count);
        AssertComesFrom(extreme, draws);
    }

    [Theory]
    [InlineData(new[] { 3.1, 4.2, 3.6, 5.9, 3.3, 4.8, 3.9, 4.4, 3.5, 7.2, 4.1, 3.8 },
        3.72982145905736, 0.607324865645221, 0.320022099757142)]
    [InlineData(new[] { 3.1, 4.2, 3.6, 4.9, 3.3, 4.8, 3.9, 4.4, 3.5, 5.0, 4.1, 3.8 },
        3.85287930402642, 0.602067659718107, -0.337411590948912)]
    public void Fit_WhenComparedWithHighPrecisionValues_Agrees(
        double[] levels, double location, double scale, double shape)
    {
        // from mpmath, where the derivatives of the log-likelihood are 0. SciPy's fit agrees to 4 digits
        var fitted = GeneralizedExtremeValue.Fit(levels);

        Assert.Equal(location, fitted.Location, 1e-6);
        Assert.Equal(scale, fitted.Scale, 1e-6);
        Assert.Equal(shape, fitted.Shape, 1e-6);
    }

    [Fact]
    public void Fit_WhenAnySettingIsMoved_IsLessLikely()
    {
        var levels = new GeneralizedExtremeValue(5, 2, 0.1).Sample(new Random(1), 100);
        var fitted = GeneralizedExtremeValue.Fit(levels);

        double[] moves = [-1e-3, 0, 1e-3];
        foreach (var location in moves)
        {
            foreach (var scale in moves)
            {
                foreach (var shape in moves)
                {
                    var moved = new GeneralizedExtremeValue(
                        fitted.Location + location, fitted.Scale + scale, fitted.Shape + shape);
                    Assert.True(levels.Sum(moved.LogDensity) <= levels.Sum(fitted.LogDensity), $"{moved}");
                }
            }
        }
    }

    [Fact]
    public void FitGumbel_WhenComparedWithHighPrecisionValues_Agrees()
    {
        // from mpmath, and SciPy's gumbel_r.fit agrees to 14 digits
        double[] levels = [3.1, 4.2, 3.6, 5.9, 3.3, 4.8, 3.9, 4.4, 3.5, 7.2, 4.1, 3.8];

        var fitted = GeneralizedExtremeValue.FitGumbel(levels);

        Assert.Equal(3.8432858942647243, fitted.Location, 1e-13);
        Assert.Equal(0.72617442034285453, fitted.Scale, 1e-13);
        Assert.Equal(0, fitted.Shape);
    }

    [Theory]
    [InlineData(new[] { 1.0, 2, 3 })]
    [InlineData(new[] { 1.0, 1, 5 })] // the lower end can come as close to the ones as it likes
    public void Fit_WhenThereAreTooFewValues_SaysThatThereIsNoShape(double[] values)
    {
        var error = Assert.Throws<CalculationException>(() => GeneralizedExtremeValue.Fit(values));

        Assert.StartsWith("values have no most likely shape", error.Message);
        Assert.True(GeneralizedExtremeValue.FitGumbel(values).Scale > 0);
    }

    [Fact]
    public void Sample_WhenRandomIsAtAnEnd_IsFinite()
    {
        foreach (var shape in new[] { -0.5, 0, 0.5 })
        {
            var extreme = new GeneralizedExtremeValue(0, 1, shape);

            Assert.True(double.IsFinite(extreme.Sample(new FixedRandom(0))));
            Assert.True(double.IsFinite(extreme.Sample(new FixedRandom(FixedRandom.Largest))));
        }
    }

    [Fact]
    public void Constructor_WhenASettingHasNoMeaning_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "location", () => new GeneralizedExtremeValue(double.NaN, 1, 0));
        Assert.Throws<ArgumentOutOfRangeException>("scale", () => new GeneralizedExtremeValue(0, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(
            "shape", () => new GeneralizedExtremeValue(0, 1, double.PositiveInfinity));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Quantile_WhenProbabilityIsOutOfRange_ThrowsArgumentOutOfRangeException(double probability)
    {
        var extreme = new GeneralizedExtremeValue(0, 1, -0.5);

        Assert.Throws<ArgumentOutOfRangeException>("probability", () => extreme.Quantile(probability));
    }
}
