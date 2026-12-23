using Covary.Numerics.Distributions;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class HypothesisTestTimeSeriesTests
{
    [Fact]
    public void LjungBox_WhenValuesAreOneToFive_MatchesHandCalculation()
    {
        // from the mean they are -2, -1, 0, 1, 2, with squares that add up to 10
        // lag 1: (2 + 0 + 0 + 2) / 10 = 0.4, and lag 2: (0 - 1 + 0) / 10 = -0.1
        // Q = 5 * 7 * (0.4^2 / 4 + 0.1^2 / 3) = 91 / 60
        var result = HypothesisTest.LjungBox([1, 2, 3, 4, 5], lags: 2);

        Assert.Equal(91.0 / 60, result.Statistic, 1e-14);

        // with 2 degrees of freedom, P(above Q) = exp(-Q / 2)
        Assert.Equal(Math.Exp(-91.0 / 120), result.PValue, 1e-14);
        Assert.Equal(new ChiSquared(2), result.NullDistribution);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-100)]
    [InlineData(-1e100)]
    public void LjungBox_WhenUnitsChange_MatchesDirectSum(double unit)
    {
        // a direct sum with 30 digits, from mpmath
        double[] values =
        [
            1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140,
            995, 935, 1110, 994, 1020, 960, 1180, 799, 958, 1140
        ];
        double[] scaled = [.. values.Select(value => value * unit)];

        var result = HypothesisTest.LjungBox(scaled, lags: 4);

        Assert.Equal(4.9426646026946384, result.Statistic, 1e-12);
        Assert.Equal(0.2932312205445691, result.PValue, 1e-12);
    }

    [Fact]
    public void LjungBox_WhenValuesRise_KeepsTheDigitsOfATinyPValue()
    {
        double[] rising = [.. Enumerable.Range(1, 100)];

        var result = HypothesisTest.LjungBox(rising, lags: 10);

        // from mpmath
        Assert.Equal(1, result.PValue / 2.748382944386616e-156, 1e-10);
    }

    [Fact]
    public void LjungBox_WhenValuesAreNoise_GivesEachPValueAsOftenAsItSays()
    {
        var random = new Random(1);
        var noise = Normal.FromStandardDeviation(0, 1);
        var pValues = new double[2_000];
        for (var i = 0; i < pValues.Length; i++)
        {
            pValues[i] = HypothesisTest.LjungBox(noise.Sample(random, 200), lags: 10).PValue;
        }

        AssertShareBelowEachLevel(pValues);
    }

    [Fact]
    public void LjungBox_WhenALineIsFittedToACurve_FindsThePatternInTheResiduals()
    {
        // the residuals of x^2 are above the line at both ends and below it in the middle
        double[] x = [.. Enumerable.Range(0, 50)];
        double[] y = [.. x.Select(value => value * value)];

        var fit = LinearRegression.Fit(x, y);

        Assert.True(HypothesisTest.LjungBox(fit.Residuals.AsSpan(), lags: 10).PValue < 1e-10);
    }

    [Fact]
    public void LjungBox_WhenArgumentsAreWrong_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>("lags", () => HypothesisTest.LjungBox([1, 2, 3], 0));
        Assert.Throws<ArgumentOutOfRangeException>("lags", () => HypothesisTest.LjungBox([1, 2, 3], 3));
        Assert.ThrowsAny<ArgumentException>(() => HypothesisTest.LjungBox([1, double.NaN, 3], 1));
        Assert.Throws<CalculationException>(() => HypothesisTest.LjungBox([0.1, 0.1, 0.1], 1));
    }
}
