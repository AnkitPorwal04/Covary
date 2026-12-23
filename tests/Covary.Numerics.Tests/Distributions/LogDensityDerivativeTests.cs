using Covary.Numerics.Calculus;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>The derivative of every log density that takes a Dual.</summary>
public class LogDensityDerivativeTests
{
    [Fact]
    public void LogDensity_WhenXIsADual_HasTheSlopeByHand()
    {
        AssertSlope(-1 / 3.0, Normal.FromStandardDeviation(2, 3).LogDensity, 5); // -(5 - 2) / 3^2
        AssertSlope(-1, new StudentT(3).LogDensity, 1); // -(3 + 1) * 1 / (3 + 1^2)
        AssertSlope(-0.5, new StudentT(3, 1, 2).LogDensity, 3); // the same 1 scale above the median, and half as steep
        AssertSlope(-0.5, new Cauchy(1, 2).LogDensity, 3); // z = 1, so -2 * 1 / (1 + 1^2) / 2
        AssertSlope(-2, new Exponential(2).LogDensity, 7);
        AssertSlope(-1.5, new Gamma(3, 2).LogDensity, 4); // (3 - 1) / 4 - 2
        AssertSlope(0, new ChiSquared(4).LogDensity, 2); // the peak is at 4 - 2
        AssertSlope(2, new Beta(3, 2).LogDensity, 0.5); // 2 / 0.5 - 1 / 0.5
        AssertSlope(-1, new LogNormal(Normal.FromStandardDeviation(0, 1)).LogDensity, 1); // log(1) is the mean
        AssertSlope(0, new Uniform(1, 3).LogDensity, 2);
        AssertSlope(-0.5, new Laplace(1, 2).LogDensity, 3);
        AssertSlope(0.5, new Laplace(1, 2).LogDensity, -4);
    }

    [Fact]
    public void LogDensity_WhenXIsADual_AgreesWithTheValuesNearby()
    {
        var distributions = HardDistributions.Continuous
            .Where(distribution => distribution.GetType().GetMethod("LogDensity", [typeof(Dual)]) is not null)
            .ToArray();
        var compared = new HashSet<Type>();

        foreach (var distribution in distributions)
        {
            foreach (var probability in new[] { 0.001, 0.1, 0.3, 0.6, 0.9, 0.999 })
            {
                var x = distribution.Quantile(probability);

                // stay on the same side of the peak of a Laplace, and inside the range
                var below = x - distribution.Quantile(0.99 * probability);
                var above = distribution.Quantile(1 - 0.99 * (1 - probability)) - x;
                var width = Math.Min(below, above);

                // a Beta or Gamma with a shape of 0.001 crowds so close to its edge that nearby values round to it
                if (width <= 1e-7 * Math.Abs(x)) continue;

                compared.Add(distribution.GetType());
                Dual atX = ((dynamic)distribution).LogDensity(new Dual(x, 1));

                Assert.Equal(distribution.LogDensity(x), atX.Value);
                var estimate = Derivative.At(distribution.LogDensity, x, width);
                Assert.True(
                    Math.Abs(estimate - atX.Derivative) * width <= 1e-7,
                    $"{distribution} at {x}: {atX.Derivative}, but the values say {estimate}");
            }
        }

        Assert.Equal(10, compared.Count);
    }

    [Fact]
    public void LogDensity_WhenTheDensityIsZero_HasADerivativeOfZero()
    {
        Func<Dual, Dual>[] onlyAboveZero =
        [
            new Exponential(2).LogDensity, new Gamma(3, 1).LogDensity, new Beta(2, 2).LogDensity,
            new LogNormal(Normal.FromVariance(0, 1)).LogDensity, new Uniform(0, 1).LogDensity
        ];

        Assert.All(onlyAboveZero, logDensity =>
        {
            var outside = logDensity(new Dual(-1, 1));
            Assert.Equal(double.NegativeInfinity, outside.Value);
            Assert.Equal(0, outside.Derivative);

            // as a part of a mixture with a normal it adds nothing at -1, where the slope of e^(-x^2 / 2) is e^(-1/2)
            var mixture = Dual.Exp(Normal.FromVariance(0, 1).LogDensity(new Dual(-1, 1))) + Dual.Exp(outside);
            Assert.Equal(Math.Exp(-0.5) / Math.Sqrt(2 * Math.PI), mixture.Derivative, 1e-15);
        });
    }

    [Fact]
    public void LogDensity_WhenXIsAtTheEdge_HasTheSlopeOnTheInside()
    {
        // x^0 is 1 all the way to the edge, and only the other factor changes
        AssertSlope(-2, new Exponential(2).LogDensity, 0);
        AssertSlope(-2, new Gamma(1, 2).LogDensity, 0);
        AssertSlope(-2, new Beta(1, 3).LogDensity, 0); // (1 - x)^2
        AssertSlope(2, new Beta(3, 1).LogDensity, 1); // x^2

        // a shape of 3 starts at a density of 0, and one of 1/2 at infinity, from where it falls infinitely fast
        AssertSlope(0, new Gamma(3, 2).LogDensity, 0);
        AssertSlope(double.NegativeInfinity, new Gamma(0.5, 2).LogDensity, 0);
    }

    [Fact]
    public void Map_OfAPriorAndOfErrors_FindsThePosteriorMode()
    {
        // the prior counts as much as one reading, so the mean is most likely (20 + 24 + 26 + 25 + 30) / 5 = 25
        var prior = Normal.FromVariance(20, 1);
        var error = Normal.FromVariance(0, 1);
        Vector<double> readings = [24, 26, 25, 30];

        var result = new Bfgs<double>(1e-9, 100).Minimize(
            p => Gradient.ByReverseMode(
                mean => -(mean.Map(prior.LogDensity).Sum() + (readings - mean[0]).Map(error.LogDensity).Sum()), p),
            [0.0]);

        Assert.Equal(25, result.Position[0], 1e-9);
    }

    [Fact]
    public void LogDensity_InAQuery_IsStillThatOfADouble()
    {
        double[] waits = [1, 2];
        var wait = new Exponential(1);

        Assert.Equal(-3, waits.Sum(wait.LogDensity));
        Assert.Equal([-1.0, -2.0], waits.Select(wait.LogDensity));
        Assert.Equal(-1, wait.LogDensity(1)); // an int could become either
    }

    private static void AssertSlope(double expected, Func<Dual, Dual> logDensity, double x) =>
        Assert.Equal(expected, logDensity(new Dual(x, 1)).Derivative, 1e-14);
}
