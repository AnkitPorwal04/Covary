using Covary.GaussianProcesses.Kernels;
using Covary.GaussianProcesses.Tests.Kernels;
using Covary.Numerics;
using Covary.Numerics.Statistics;

namespace Covary.GaussianProcesses.Tests;

public class JointPredictionTests
{
    [Fact]
    public void PredictJoint_WhenGivenOneObservation_MatchesClosedForm()
    {
        var posterior = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 1).Fit([0], [2]);

        var joint = posterior.PredictJoint([0, 1]);

        // Ky = 1 + 1 = 2, so alpha = 2 / 2 = 1 and mean = k(x, 0)
        Assert.Equal(1, joint.Mean[0], precision: 12);
        Assert.Equal(Math.Exp(-0.5), joint.Mean[1], precision: 12);

        // covariance = k(s, t) - k(s, 0) * k(t, 0) / 2
        Assert.Equal(0.5, joint.Covariance[0, 0], precision: 12);
        Assert.Equal(Math.Exp(-0.5) / 2, joint.Covariance[0, 1], precision: 12);
        Assert.Equal(1 - Math.Exp(-1) / 2, joint.Covariance[1, 1], precision: 12);
    }

    [Fact]
    public void PredictJoint_WhenGivenTwoObservations_MatchesClosedForm()
    {
        var posterior = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 1).Fit([0, 1], [1, 2]);

        var joint = posterior.PredictJoint([0, 2]);

        // Ky = [2 a; a 2] with a = exp(-0.5), so Ky^-1 = [2 -a; -a 2] / (4 - a^2)
        // the points 0 and 2 have covariances [1 a] and [c a] with the observations, where c = exp(-2)
        // covariance(0, 0) = 1 - (2 + 2a^2 - 2a^2) / (4 - a^2)     = 1 - 2 / 3.632121
        // covariance(0, 2) = c - (2c + 2a^2 - a^2 - c * a^2) / (4 - a^2)
        //                  = 0.135335 - 0.588763 / 3.632121
        // covariance(2, 2) = 1 - (2c^2 + 2a^2 - 2c * a^2) / (4 - a^2)
        //                  = 1 - 0.672816 / 3.632121
        Assert.Equal(0.449357, joint.Covariance[0, 0], precision: 6);
        Assert.Equal(-0.026764, joint.Covariance[0, 1], precision: 6);
        Assert.Equal(0.814759, joint.Covariance[1, 1], precision: 6);
    }

    [Fact]
    public void PredictJoint_WhenGridIsUnorderedWithRepeats_MatchesPredictAtEachPoint()
    {
        var gp = new GaussianProcess(new Rbf(1, 2) + new Periodic(1, 3, 0.5), 0.1, new LinearMean(2, 3));
        var posterior = gp.Fit([0, 1, 2.5], [1, 6, 9]);
        double[] grid = [2, 0.5, 2, -1];

        var joint = posterior.PredictJoint(grid);

        for (var i = 0; i < grid.Length; i++)
        {
            var single = posterior.Predict(grid[i]);

            Assert.Equal(single.Mean, joint.Mean[i], precision: 12);
            Assert.Equal(single.Variance, joint.Covariance[i, i], precision: 12);
            Assert.Equal(joint.Covariance[0, i], joint.Covariance[i, 0]);
        }

        var draw = joint.Sample(new Random(1));
        Assert.Equal(draw[0], draw[2], precision: 12);
    }

    [Fact]
    public void PredictJoint_WhenGridIsDense_SamplesHaveTheRequestedCovariance()
    {
        const int Count = 5_000;
        var kernel = new Rbf(lengthScale: 1, variance: 1);
        var random = new Random(1);

        // neighbours are 0.05 apart, so each point is almost fully determined by the others
        double[] grid = [.. Enumerable.Range(0, 30).Select(i => 0.05 * i)];
        var joint = new GaussianProcess(kernel, noiseVariance: 1).Fit([0], [2]).PredictJoint(grid);

        var draws = Enumerable.Range(0, Count).Select(_ => joint.Sample(random)).ToArray();

        // the closed form for one observation of 2 at 0 with noise 1
        double Mean(int i) => kernel.Covariance(grid[i], 0);
        double Expected(int i, int j) => kernel.Covariance(grid[i], grid[j]) - Mean(i) * Mean(j) / 2;

        for (var i = 0; i < grid.Length; i++)
        {
            for (var j = 0; j <= i; j++)
            {
                // from n draws, a covariance has standard error root((c_{i,i} * c_{j,j} + c_{i,j}^2) / n). Allow 5
                var expected = Expected(i, j);
                var error = Math.Sqrt((Expected(i, i) * Expected(j, j) + expected * expected) / Count);

                Assert.Equal(expected, draws.Average(draw => (draw[i] - Mean(i)) * (draw[j] - Mean(j))), 5 * error);
            }
        }
    }

    [Fact]
    public void PredictJoint_WhenGridValueIsNotFinite_ThrowsArgumentException()
    {
        var posterior = new GaussianProcess(new Rbf(1, 1), 0.1).Fit([0], [1]);

        Assert.Throws<ArgumentException>("points", () => posterior.PredictJoint([0, double.NaN]));
    }

    [Fact]
    public void PredictJoint_WhenCovarianceIsNotFinite_ThrowsNamingThePoint()
    {
        var posterior = new GaussianProcess(new LineThroughZero(), noiseVariance: 1).Fit([0], [1]);

        // the observation at 0 says nothing about the slope, so the mean is 0, but the variance is (1e200)^2
        var exception = Assert.Throws<CalculationException>(() => posterior.PredictJoint([1, 1e200]));

        Assert.Contains("points[1]", exception.Message);
    }

    [Fact]
    public void PredictJoint_WhenCovarianceWithAnObservationOverflows_ThrowsNamingThePoint()
    {
        // the covariance of the two points is 1e150 * 1e200, which is past the largest double
        var posterior = new GaussianProcess(new LineThroughZero(), noiseVariance: 1).Fit([1e150], [1e150]);

        var exception = Assert.Throws<CalculationException>(() => posterior.PredictJoint([1, 1e200]));

        Assert.Contains("points[1]", exception.Message);
    }

    [Fact]
    public void PredictJoint_WhenMeanOverflows_ThrowsNamingThePoint()
    {
        // the function is known almost exactly, but its value is 10 * 1e308
        var posterior = new GaussianProcess(new LineThroughZero(), noiseVariance: 0).Fit([1], [10]);

        var exception = Assert.Throws<CalculationException>(() => posterior.PredictJoint([1e308]));

        Assert.Contains("points[0]", exception.Message);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1 << 20)] // the rounding errors grow with the prior variance
    public void PredictJoint_WhenVarianceIsMuchSmallerThanThePrior_AllowsForRounding(double variance)
    {
        // no variance left is above 1e-4 times the prior's, but the rounding errors are still the size of the prior's
        double[] x = [.. Enumerable.Range(0, 10).Select(i => 5.0 * i / 9)];
        double[] grid = [.. Enumerable.Range(0, 60).Select(i => 5.0 * i / 59)];
        var model = new GaussianProcess(new Rbf(1, variance), noiseVariance: 1e-6 * variance);

        var joint = model.Fit(x, [.. x.Select(Math.Sin)]).PredictJoint(grid);

        Assert.Equal(Math.Sin(grid[30]), joint.Mean[30], tolerance: 1e-2);
    }

    [Fact]
    public void PredictJoint_WhenThePriorVarianceGrows_KeepsTheVarianceOfSmallValues()
    {
        // the variance is 17 at 4 and 1e12 at 1e6, and rounding at 1e6 says nothing about the values at 4 and 6
        const int Count = 5_000;
        var kernel = new FunctionKernel((x1, x2) => x1 * x2 + Math.Exp(-(x1 - x2) * (x1 - x2) / 2));
        var joint = new GaussianProcess(kernel, noiseVariance: 0.01).Fit([1, 2], [1, 2]).PredictJoint([4, 6, 1e6]);
        var random = new Random(1);

        var differences = Enumerable.Range(0, Count).Select(_ => joint.Sample(random)).Select(f => f[1] - f[0]);

        // Var(f(6) - f(4)) = Var(f(6)) + Var(f(4)) - 2 * Cov(f(6), f(4)), worked out with 50 digits in mpmath
        // a variance v estimated from n normal draws has standard error root(2 / n) * v. Allow 5
        const double Expected = 2.746911933;
        Assert.Equal(Expected, differences.ToArray().SampleVariance(), 5 * Math.Sqrt(2.0 / Count) * Expected);
    }

    [Fact]
    public void PredictJoint_WhenThePriorFixesAPoint_EveryDrawPassesThroughIt()
    {
        // every curve is a line through zero, so the variance at 0 is exactly 0, on its own and beside other points
        var posterior = new GaussianProcess(new LineThroughZero(), noiseVariance: 1).Fit([1], [1]);

        var beside = posterior.PredictJoint([0, 1]).Sample(new Random(1));

        Assert.Equal(0, posterior.PredictJoint([0]).Sample(new Random(1))[0]);
        Assert.Equal(0, beside[0]);
        Assert.NotEqual(posterior.Predict(1).Mean, beside[1]);
    }

    [Fact]
    public void PredictJoint_AtExactObservations_HasNoVarianceBelowZero()
    {
        // on paper the variances here are 0, and a double could leave some of them at -4e-16
        double[] x = [.. Enumerable.Range(0, 12).Select(i => 0.8 * i)];
        var posterior = new GaussianProcess(new Rbf(1, 3), noiseVariance: 0).Fit(x, [.. x.Select(Math.Sin)]);

        var covariance = posterior.PredictJoint(x).Covariance;

        for (var i = 0; i < x.Length; i++)
        {
            // the deviation is about a ten-millionth of the prior's
            Assert.InRange(covariance[i, i], 1e-15, 1e-12);
        }
    }

    [Fact]
    public void PredictJoint_WhenExactObservationsAlmostTouch_AgreesWithPredict()
    {
        // the observations have covariance exp(-1.445e-16) = 1 - 1.445e-16, but the nearest double is 1 - 1.11e-16
        // on its own, that is 23% too little variance at the second observation
        var posterior = new GaussianProcess(new Rbf(1, 1), noiseVariance: 0).Fit([0, 1.7e-8], [1, 1]);

        var joint = posterior.PredictJoint([0, 0.5, 1]);

        Assert.True(joint.Covariance[0, 0] > 0);
        Assert.Equal(posterior.Predict(0.5).Variance, joint.Covariance[1, 1], tolerance: 1e-14);
        Assert.InRange(joint.Covariance[2, 2], 0.6, 1 - Math.Exp(-1)); // at most what one observation at 0 leaves
    }

    [Fact]
    public void Predictions_WhenKernelGivesANegativeVariance_AskForAValidKernel()
    {
        // a noise variance of 2 hides the -1 from Fit, which only sees 2 - 1 = 1
        var posterior = new GaussianProcess(new FunctionKernel((_, _) => -1), noiseVariance: 2).Fit([0], [1]);

        var single = Assert.Throws<CalculationException>(() => posterior.Predict(1));
        var joint = Assert.Throws<CalculationException>(() => posterior.PredictJoint([1]));

        Assert.Contains("check that it gives valid covariances", single.Message);
        Assert.Contains("check that it gives valid covariances", joint.Message);
    }
}
