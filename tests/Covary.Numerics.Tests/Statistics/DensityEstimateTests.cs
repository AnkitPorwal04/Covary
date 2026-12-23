using Covary.Numerics.Calculus;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

public class DensityEstimateTests
{
    [Fact]
    public void Density_WhenGivenTwoValues_AveragesTheirBumps()
    {
        var estimate = DensityEstimate.Fit([0, 2], bandwidth: 1);

        // the standard normal density is 0.398942 at 0, 0.241971 at 1 and 0.053991 at 2
        // halfway between the values both bumps give 0.241971, and at either value it is (0.398942 + 0.053991) / 2
        Assert.Equal(0.241971, estimate.Density(1), precision: 6);
        Assert.Equal(0.226467, estimate.Density(0), precision: 6);
        Assert.Equal(1, estimate.Bandwidth);
    }

    [Theory]
    [InlineData(-1, 0.0038210113321107786)]
    [InlineData(1, 0.16223745290795353)]
    [InlineData(3.5, 0.1252507968434653)]
    [InlineData(20, 1.2941199718446655e-48)]
    public void Density_WhenComparedWithMoreDigits_Agrees(double x, double expected)
    {
        // expected values are the sum of the bumps to 40 digits, from Python's mpmath. SciPy's gaussian_kde agrees
        var estimate = DensityEstimate.Fit([3, 1, 4, 1, 5, 9, 2, 6], bandwidth: 0.75);

        Assert.Equal(expected, estimate.Density(x), 1e-13 * expected);
    }

    [Fact]
    public void Density_WhenIntegrated_HasTheMeanOfTheValuesAndALargerVariance()
    {
        var random = new Random(1);
        for (var repeat = 0; repeat < 3; repeat++)
        {
            double[] values = [.. Enumerable.Range(0, 30).Select(_ => -Math.Log(1 - random.NextDouble()))];
            var estimate = DensityEstimate.Fit(values);
            var mean = values.Mean();

            // a draw is one of the values plus an independent normal error, so their variances add up
            var variance = values.PopulationVariance() + estimate.Bandwidth * estimate.Bandwidth;

            // 10 bandwidths beyond the values, the bumps are down to 1e-22 of their height
            var from = values.Min() - 10 * estimate.Bandwidth;
            var to = values.Max() + 10 * estimate.Bandwidth;
            Assert.Equal(1, Integral.Between(estimate.Density, from, to), 1e-9);
            Assert.Equal(mean, Integral.Between(x => x * estimate.Density(x), from, to), 1e-9);
            Assert.Equal(
                variance, Integral.Between(x => (x - mean) * (x - mean) * estimate.Density(x), from, to), 1e-9);
        }
    }

    [Fact]
    public void Bandwidth_WhenNotGiven_FollowsSilvermansRule()
    {
        // 32^(-1/5) = 1/2. The numbers 0 to 31 have a sample variance of 32 * 33 / 12 = 88
        double[] values = [.. Enumerable.Range(0, 32).Select(i => (double)i)];
        Assert.Equal(0.45 * Math.Sqrt(88), DensityEstimate.Fit(values).Bandwidth, precision: 12);

        // the quartiles are 31 / 2 apart, and one wild value does not move them
        values[31] = 1e6;
        Assert.Equal(0.45 * 15.5 / 1.34, DensityEstimate.Fit(values).Bandwidth, precision: 12);
    }

    [Fact]
    public void Bandwidth_WhenMostValuesAreEqual_FollowsTheDeviation()
    {
        double[] equal = [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 5];
        double[] onlyRounding = [0.3, 0.3, 0.3, 0.3, 0.1 + 0.2, 0.1 + 0.2, 0.1 + 0.2, 5];

        // the quartiles are 0 and 5e-17 apart, and a bump that narrow would be a spike
        // one value of 8 that is 4.7 above the rest gives a sample variance of 4.7^2 / 8
        var expected = 0.9 * 4.7 / Math.Sqrt(8) * Math.Pow(8, -0.2);
        Assert.Equal(expected, DensityEstimate.Fit(equal).Bandwidth, precision: 12);
        Assert.Equal(expected, DensityEstimate.Fit(onlyRounding).Bandwidth, precision: 12);
    }

    [Fact]
    public void Density_WhenThereAreTwoPeaks_NeedsASmallerBandwidthThanTheRuleGives()
    {
        // half of the values are spread evenly over 0 to 1 and half over 10 to 11, so the true density there is 1/2
        double[] left = [.. Enumerable.Range(0, 100).Select(i => (i + 0.5) / 100)];
        double[] values = [.. left, .. left.Select(value => 10 + value)];

        // the rule measures the distance between the peaks, and not how wide they are
        Assert.True(DensityEstimate.Fit(values).Density(0.5) < 0.15);
        Assert.Equal(0.5, DensityEstimate.Fit(values, bandwidth: 0.1).Density(0.5), precision: 4);
    }

    [Theory]
    [InlineData(1, 1e9)]
    [InlineData(1024, 0)]
    [InlineData(1e-100, 0)]
    [InlineData(1e100, 0)]
    public void Density_WhenUnitsOrOrderChange_IsTheSameCurve(double scale, double offset)
    {
        double[] values = [0.25, 1, 1.5, 3, 4.75];
        var estimate = DensityEstimate.Fit(values);
        var changed = DensityEstimate.Fit([.. values.Reverse().Select(value => value * scale + offset)]);

        // probability per centimetre is 1/100 of probability per metre
        Assert.Equal(estimate.Bandwidth, changed.Bandwidth / scale, precision: 12);
        Assert.Equal(estimate.Density(2), changed.Density(2 * scale + offset) * scale, precision: 12);
    }

    [Fact]
    public void Density_WhenTheCallerChangesTheValues_StaysTheSame()
    {
        double[] values = [1, 2, 3];
        var estimate = DensityEstimate.Fit(values);
        var before = estimate.Density(2);

        values[1] = 100;

        Assert.Equal(before, estimate.Density(2));
    }

    [Fact]
    public void Density_WhenGivenNaNOrInfinity_ReturnsNaNOrTheLimit()
    {
        var estimate = DensityEstimate.Fit([1, 2]);

        Assert.Equal(double.NaN, estimate.Density(double.NaN));
        Assert.Equal(0, estimate.Density(double.NegativeInfinity));
        Assert.Equal(0, estimate.Density(double.PositiveInfinity));
    }

    [Theory]
    [InlineData(2.0, 2.0, 2.0)]
    [InlineData(0.1 + 0.2, 0.3, 0.3)]
    public void Fit_WhenValuesDoNotVary_NeedsABandwidth(params double[] values)
    {
        var error = Assert.Throws<CalculationException>(() => DensityEstimate.Fit(values));
        Assert.Contains("do not vary enough", error.Message);

        // with one it is a single normal bump, 1 / root(2 * pi) = 0.398942 high for a bandwidth of 1
        Assert.Equal(0.398942, DensityEstimate.Fit(values, bandwidth: 1).Density(values[0]), precision: 6);
    }

    [Fact]
    public void Fit_WhenValuesAreMissingOrNotFinite_Throws()
    {
        Assert.Throws<ArgumentException>("values", () => DensityEstimate.Fit([]));
        Assert.Throws<ArgumentException>("values", () => DensityEstimate.Fit([5]));

        var error = Assert.Throws<ArgumentException>("values", () => DensityEstimate.Fit([1, double.NaN], 1));
        Assert.Contains("values[1]", error.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Fit_WhenBandwidthIsNotAboveZeroAndFinite_Throws(double bandwidth)
    {
        Assert.Throws<ArgumentOutOfRangeException>("bandwidth", () => DensityEstimate.Fit([1, 2], bandwidth));
    }
}
