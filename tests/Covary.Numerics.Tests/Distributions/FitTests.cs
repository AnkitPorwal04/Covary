using Covary.Numerics.Distributions;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>What every Fit promises.</summary>
public class FitTests
{
    /// <summary>Samples are drawn from these, and fitted by the same type.</summary>
    public static readonly object[] Continuous =
    [
        Normal.FromVariance(0, 1), Normal.FromVariance(1000, 0.01), Normal.FromVariance(-5, 1e20),
        new Exponential(3), new Exponential(1e-100),
        new Gamma(0.05, 2), new Gamma(2, 0.5), new Gamma(500, 1e-100), new Gamma(1e6, 3),
        new LogNormal(Normal.FromVariance(0, 1)), new LogNormal(Normal.FromVariance(-50, 9)),
        new Laplace(0, 1), new Laplace(1000, 0.1),
        new Pareto(0.5, 2), new Pareto(5, 1000),
        new Weibull(0.2, 5), new Weibull(2, 10), new Weibull(1000, 3),
        new InverseGaussian(1, 0.1), new InverseGaussian(1e10, 5e10), new InverseGaussian(3, 1e5),
        new Beta(0.1, 1000), new Beta(0.5, 0.5), new Beta(300, 300),
        new GeneralizedExtremeValue(0, 1, 0), new GeneralizedExtremeValue(1000, 0.1, 0.2),
        new GeneralizedExtremeValue(-5, 1e10, -0.3),
        new GeneralizedPareto(0, 1, 0), new GeneralizedPareto(0, 1e-100, 0.4), new GeneralizedPareto(-5, 1e10, -0.3)
    ];

    public static readonly object[] WholeNumbers =
    [
        new Poisson(0.01), new Poisson(3), new Poisson(1000),
        Geometric.CountingTrials(0.3), Geometric.CountingTrials(1e-3)
    ];

    [Fact]
    public void Fit_MakesTheValuesMoreLikelyThanOtherSettings() =>
        Assert.All(Continuous.Concat(WholeNumbers), (dynamic distribution) =>
        {
            // an odd number, because a Laplace does equally well with any mean between the middle two values
            dynamic values = distribution.Sample(new Random(1), 1001);
            dynamic fitted = Fit(distribution, values);
            double LogLikelihood(dynamic other) => ((Array)values).Cast<dynamic>().Sum(x =>
                (double)(x is int ? other.LogProbability(x) : other.LogDensity(x)));
            var best = LogLikelihood(fitted);

            // move the settings together as well. If both settings of a gamma are twice too large, the mean is right,
            // and moving only one of them makes things worse
            double[] moves = [-0.001, 0, 0.001];
            foreach (var first in moves)
            {
                foreach (var second in moves)
                {
                    var moved = Move(fitted, first, second);
                    Assert.True(LogLikelihood(moved) <= best, $"{moved} is more likely than {fitted}");
                }
            }

            // the true settings are less likely, but not by much: with 2 settings, twice the difference has a
            // chi-squared distribution with 2 degrees of freedom, which is above 20 once in 20,000 samples
            Assert.InRange(best - LogLikelihood(distribution), 0, 10);
        });

    [Fact]
    public void Fit_WhenThereAreNoValues_ThrowsArgumentException()
    {
        double[] values = [];
        int[] counts = [];
        Assert.All(Continuous, like => Assert.Throws<ArgumentException>("values", () => Fit(like, values)));
        Assert.All(WholeNumbers, like => Assert.Throws<ArgumentException>(() => Fit(like, counts)));
    }

    [Fact]
    public void Fit_WhenAValueIsNotFinite_ThrowsArgumentException() =>
        Assert.All(Continuous, distribution =>
        {
            Assert.Throws<ArgumentException>("values", () => Fit(distribution, [1, 2, double.NaN]));
            Assert.Throws<ArgumentException>("values", () => Fit(distribution, [1, 2, double.PositiveInfinity]));
        });

    [Fact]
    public void Fit_WhenTheValuesDoNotVary_ThrowsCalculationException() =>
        // these two fit one setting, and one value is enough for that
        Assert.All(Continuous.Where(distribution => distribution is not (Exponential or Pareto)), distribution =>
        {
            Assert.Throws<CalculationException>(() => Fit(distribution, [0.3]));
            Assert.Throws<CalculationException>(() => Fit(distribution, [0.3, 0.3, 0.3]));
            Assert.Throws<CalculationException>(() => Fit(distribution, [0.1 + 0.2, 0.3, 0.3]));

            // the logs of these are 0 and 2e-16, which is a small spread, but not next to their size
            // a beta takes no value above 1
            if (distribution is not Beta)
                Assert.Throws<CalculationException>(() => Fit(distribution, [1.0, 1, Math.BitIncrement(1.0)]));
        });

    private static object Fit(object distribution, double[] values) => distribution switch
    {
        Normal => Normal.Fit(values),
        Exponential => Exponential.Fit(values),
        Gamma => Gamma.Fit(values),
        LogNormal => LogNormal.Fit(values),
        Laplace => Laplace.Fit(values),
        Pareto pareto => Pareto.Fit(values, pareto.Min),
        Weibull => Weibull.Fit(values),
        InverseGaussian => InverseGaussian.Fit(values),
        Beta => Beta.Fit(values),
        GeneralizedExtremeValue => GeneralizedExtremeValue.Fit(values),
        GeneralizedPareto pareto => GeneralizedPareto.Fit(values, pareto.Threshold),
        _ => throw new ArgumentException($"Add the Fit of {distribution} here")
    };

    private static object Fit(object distribution, int[] counts) => distribution switch
    {
        Poisson => Poisson.Fit(counts),
        Geometric => Geometric.Fit(counts),
        _ => throw new ArgumentException($"Add the Fit of {distribution} here")
    };

    /// <summary>Moves each setting by a share of its size, or a mean by a share of the standard deviation.</summary>
    private static object Move(object distribution, double first, double second) => distribution switch
    {
        Normal normal => Normal.FromStandardDeviation(
            normal.Mean + first * normal.StandardDeviation, normal.StandardDeviation * (1 + second)),
        Exponential exponential => new Exponential(exponential.Rate * (1 + first)),
        Gamma gamma => new Gamma(gamma.Shape * (1 + first), gamma.Rate * (1 + second)),
        LogNormal logNormal => new LogNormal((Normal)Move(logNormal.Log, first, second)),
        Laplace laplace => new Laplace(laplace.Mean + first * laplace.Scale, laplace.Scale * (1 + second)),
        Pareto pareto => new Pareto(pareto.Shape * (1 + first), pareto.Min),
        Weibull weibull => new Weibull(weibull.Shape * (1 + first), weibull.Scale * (1 + second / weibull.Shape)),
        InverseGaussian inverse => new InverseGaussian(inverse.Mean * (1 + first), inverse.Shape * (1 + second)),
        Beta beta => new Beta(beta.A * (1 + first), beta.B * (1 + second)),
        GeneralizedExtremeValue extreme => new GeneralizedExtremeValue(
            extreme.Location + first * extreme.Scale, extreme.Scale * (1 + second), extreme.Shape + first),
        GeneralizedPareto pareto => new GeneralizedPareto(
            pareto.Threshold, pareto.Scale * (1 + first), pareto.Shape + second),
        Poisson poisson => new Poisson(poisson.Mean * (1 + first)),
        Geometric geometric => Geometric.CountingTrials(geometric.SuccessProbability * (1 + first)),
        _ => throw new ArgumentException($"Add the settings of {distribution} here")
    };
}
