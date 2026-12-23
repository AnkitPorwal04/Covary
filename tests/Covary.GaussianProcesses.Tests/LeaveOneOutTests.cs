using Covary.GaussianProcesses.Kernels;
using Covary.Numerics;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests;

public class LeaveOneOutTests
{
    [Fact]
    public void PredictLeaveOneOut_WhenThereAreTwoObservations_MatchesHandWorking()
    {
        var model = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.1);

        var predictions = model.Fit([0, 1], [1, 2]).PredictLeaveOneOut();

        // the covariance of the two is a = exp(-1/2), and each has a variance of 1 + 0.1
        // from y = 2 alone, the first has the mean a / 1.1 * 2 and the variance 1.1 - a^2 / 1.1
        var a = Math.Exp(-0.5);
        Assert.Equal(a / 1.1 * 2, predictions[0].Mean, 1e-14);
        Assert.Equal(a / 1.1 * 1, predictions[1].Mean, 1e-14);
        Assert.Equal(1.1 - a * a / 1.1, predictions[0].Variance, 1e-14);
        Assert.Equal(1.1 - a * a / 1.1, predictions[1].Variance, 1e-14);
    }

    [Fact]
    public void PredictLeaveOneOut_WhenKernelsAreAddedAndMultiplied_AgreesWithReferenceValues()
    {
        // expected values are from Python's mpmath with 50 digits, which left out each observation in turn
        var kernel = new Rbf(4, 2) * new Periodic(1.1, 2.7, 1.5) + new Matern32(0.6, 0.5);
        var model = new GaussianProcess(kernel, noiseVariance: 0.3);
        (double Mean, double Variance)[] expected =
        [
            (-0.69672432681886739, 1.9796826821842065),
            (1.8719324647448013, 1.4792848023980287),
            (-0.61028234597605273, 3.0875189553208914),
            (2.2838193414067321, 0.93154079229738537),
            (2.6129273156129822, 0.96039853287082416)
        ];

        var predictions = model.Fit([0, 0.4, 1.1, 3, 3.2], [1, -2, 0.5, 4, 3]).PredictLeaveOneOut();

        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i].Mean, predictions[i].Mean, 1e-13);
            Assert.Equal(expected[i].Variance, predictions[i].Variance, 1e-13);
        }
    }

    public static TheoryData<Kernel> Kernels => new()
    {
        new Rbf([1, 2], 1),
        new Matern52(2, 3).On(0) + new RationalQuadratic(1, 0.7, 2).On(1),
        new Periodic(1, 3, 1).On(0) * new Rbf([5, 1], 1),
        new Linear(0.5, 2, center: 0).On(0) + new Matern12(1, 1).On(1)
    };

    [Theory]
    [MemberData(nameof(Kernels))]
    public void PredictLeaveOneOut_WithTwoInputsAndAMean_MatchesFittingAgainWithoutEachOne(Kernel kernel)
    {
        // rows 2 and 3 are the same point, measured twice
        double[][] x = [[0, 1], [0.4, -1], [1.1, 0.3], [1.1, 0.3], [3, 2], [3.2, -0.5]];
        double[] y = [101, 98, 100.5, 101.5, 104, 103];
        var model = new GaussianProcess(kernel, 0.1, new ConstantMean(100));

        var predictions = model.Fit(Matrix<double>.From(x), y).PredictLeaveOneOut();

        for (var i = 0; i < y.Length; i++)
        {
            var others = Enumerable.Range(0, y.Length).Where(j => j != i).ToArray();
            var expected = model
                .Fit(Matrix<double>.From([.. others.Select(j => x[j])]), [.. others.Select(j => y[j])])
                .PredictObservation(x[i]);

            Assert.Equal(expected.Mean, predictions[i].Mean, 1e-12);
            Assert.Equal(expected.Variance, predictions[i].Variance, 1e-13);
        }
    }

    [Fact]
    public void PredictLeaveOneOut_WhenOneObservationIsWrong_ShowsWhichOne()
    {
        // a sine, with 1 added to the reading at x = 3
        double[] x = [.. Enumerable.Range(0, 13).Select(i => i / 2.0)];
        double[] y = [.. x.Select(t => Math.Sin(t) + (t == 3 ? 1 : 0))];
        var posterior = new GaussianProcess(new Rbf(1.5, 1), noiseVariance: 0.01).Fit(x, y);

        var surprises = posterior.PredictLeaveOneOut()
            .Select((p, i) => Math.Abs(y[i] - p.Mean) / p.StandardDeviation).ToArray();

        Assert.Equal(3, x[Array.IndexOf(surprises, surprises.Max())]);
        Assert.True(surprises.Max() > 5);
    }

    [Fact]
    public void PredictLeaveOneOut_WhenThereIsOneObservation_ReturnsThePriorWithNoise()
    {
        var model = new GaussianProcess(new Rbf(1, 2), 0.5, new ConstantMean(3));

        Assert.Equal([new Prediction(3, 2.5)], model.Fit([0], [10]).PredictLeaveOneOut());
    }

    [Fact]
    public void PredictLeaveOneOut_WhenYChangesAfterFit_IsNotAffected()
    {
        double[] y = [1, 2];
        var posterior = new GaussianProcess(new Rbf(1, 1), 0.1).Fit([0, 1], y);
        var before = posterior.PredictLeaveOneOut();

        y[0] = 50;

        Assert.Equal(before, posterior.PredictLeaveOneOut());
    }

    [Fact]
    public void PredictLeaveOneOut_WhenObservationsAreExact_AllowsForRounding()
    {
        // training on these exact readings ends near these settings. Without the noise that Fit adds, ten of the
        // variances came out below the noise of the model, which cannot be
        double[] x = [.. Enumerable.Range(0, 25).Select(i => i / 4.0)];
        double[] y = [.. x.Select(Math.Sin)];
        var kernel = new Rbf(1.613879848461183, 0.24921284399374496);

        var predictions = new GaussianProcess(kernel, 7.880426771347586e-17).Fit(x, y).PredictLeaveOneOut();

        for (var i = 0; i < x.Length; i++)
        {
            Assert.True(predictions[i].Variance > 25 * 5 * 2.2e-15 * kernel.Variance);
            Assert.Equal(y[i], predictions[i].Mean, 3 * predictions[i].StandardDeviation);
        }
    }
}
