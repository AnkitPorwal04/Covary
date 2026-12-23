using Covary.GaussianProcesses.Kernels;
using Covary.GaussianProcesses.Tests.Kernels;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;

namespace Covary.GaussianProcesses.Tests;

public class SeveralInputsTests
{
    private readonly GaussianProcess _model = new(new Rbf([1, 2], variance: 1), noiseVariance: 1);

    [Fact]
    public void Predict_WhenGivenWorkedExample_ReturnsExpectedMeanAndVariance()
    {
        // one observation of 2 at (0, 0), and Ky = 1 + 1 = 2, so alpha = 2 / 2 = 1
        var posterior = _model.Fit(Matrix<double>.From([[0, 0]]), [2]);

        // the point (1, 2) is one length scale away in each input, so k = exp(-(1 + 1) / 2) = exp(-1)
        // mean = k * alpha, and variance = 1 - k^2 / 2
        var value = posterior.Predict([1, 2]);
        Assert.Equal(Math.Exp(-1), value.Mean, precision: 12);
        Assert.Equal(1 - Math.Exp(-2) / 2, value.Variance, precision: 12);

        // a new observation there has the noise of 1 as well
        var observation = posterior.PredictObservation([1, 2]);
        Assert.Equal(value.Mean, observation.Mean);
        Assert.Equal(value.Variance + 1, observation.Variance, precision: 12);
    }

    [Fact]
    public void Predict_WhenAnInputIsACategory_TreatsTheOthersAlike()
    {
        // one reading of 2 at the harbour, and Ky = 1 + 1 = 2, so alpha = 2 / 2 = 1
        var inputs = new Inputs<string>(["harbour", "beach", "pier"]).Category("place", place => place);
        var model = new GaussianProcess(new Rbf([1, 1, 1], variance: 1), noiseVariance: 1);
        var posterior = model.Fit(Matrix<double>.From([inputs.Row("harbour")]), [2]);

        // two places differ by 1 in two columns, so k = exp(-(1 + 1) / 2) = exp(-1) for both
        Assert.Equal(1, posterior.Predict(inputs.Row("harbour")).Mean, precision: 12);
        Assert.Equal(Math.Exp(-1), posterior.Predict(inputs.Row("beach")).Mean, precision: 12);
        Assert.Equal(Math.Exp(-1), posterior.Predict(inputs.Row("pier")).Mean, precision: 12);
    }

    [Fact]
    public void Fit_WhenTableHasOneColumn_MatchesAnArray()
    {
        var model = new GaussianProcess(new Rbf(1, 2) + new Periodic(1, 3, 1), 0.1, new LinearMean(2, 3));

        var fromArray = model.Fit([0, 1, 2.5], [4, 5, 9]);
        var fromTable = model.Fit(Matrix<double>.From([[0], [1], [2.5]]), [4, 5, 9]);

        Assert.Equal(fromArray.LogMarginalLikelihood, fromTable.LogMarginalLikelihood);
        Assert.Equal(fromArray.Predict(0.7), fromTable.Predict([0.7]));
    }

    [Fact]
    public void Predict_WhenTableChangesAfterFit_ReturnsSamePrediction()
    {
        var x = Matrix<double>.From([[0, 0], [1, 1]]);
        var posterior = _model.Fit(x, [1, 2]);
        var before = posterior.Predict([0.5, 0.5]);

        x[0, 1] = 50;

        Assert.Equal(before, posterior.Predict([0.5, 0.5]));
    }

    [Fact]
    public void ScoreGradient_WhenEachSettingIsNudged_ReturnsMatchingGradient()
    {
        var kernel = (new Rbf([1, 2], 1) + new Periodic(1, 3, 1).On(0))
            * new Matern52(3, 1).On(1);
        var model = new GaussianProcess(kernel, 0.1);
        var x = Matrix<double>.From([[0, 1], [0.4, -1], [1.1, 0.3], [3, 2], [3.2, -0.5]]);
        double[] y = [1, -2, 0.5, 4, 3];

        GradientCheck.MatchesNudges(
            logs => model.WithLogSettings(logs).Fit(x, y).LogMarginalLikelihood,
            model.LogSettings,
            model.Fit(x, y).ScoreGradient());
    }

    [Fact]
    public void Fit_WhenKernelOrMeanTakesAnotherNumberOfInputs_ThrowsNamingIt()
    {
        var x = Matrix<double>.From([[0, 0], [1, 1]]);
        var oneInputKernel = new GaussianProcess(new Rbf(1, 1), 0.1);
        var oneInputMean = new GaussianProcess(new Rbf([1, 2], 1), 0.1, new LinearMean(2, 3));

        var badKernel = Assert.Throws<ArgumentException>(() => oneInputKernel.Fit(x, [1, 2]));
        var badMean = Assert.Throws<ArgumentException>(() => oneInputMean.Fit(x, [1, 2]));
        var badArray = Assert.Throws<ArgumentException>(() => _model.Fit([0, 1], [1, 2]));

        Assert.Contains("inputs for Rbf is 1, but the points have 2", badKernel.Message);
        Assert.Contains("inputs for LinearMean is 1, but the points have 2", badMean.Message);
        Assert.Contains("inputs for Rbf is 2, but the points have 1", badArray.Message);
    }

    [Fact]
    public void Predict_WhenPointHasAnotherNumberOfInputs_ThrowsArgumentException()
    {
        // a kernel with On takes any number of inputs, so the posterior has to compare the point with the observations
        var x = Matrix<double>.From([[0, 0], [1, 1]]);
        var posterior = new GaussianProcess(new Rbf(1, 1).On(0), 0.1).Fit(x, [1, 2]);

        Assert.Throws<ArgumentException>("x", () => posterior.Predict(0));
        Assert.Throws<ArgumentException>("x", () => posterior.Predict([0, 0, 0]));
        Assert.Throws<ArgumentException>("x", () => posterior.PredictObservation(0));
        Assert.Throws<ArgumentException>("x", () => posterior.PredictObservation([]));
        Assert.Throws<ArgumentException>("points", () => posterior.PredictJoint([0, 1]));
    }

    [Fact]
    public void Predict_WhenAListOfManyPointsIsGiven_SaysWhatToDo()
    {
        var posterior = new GaussianProcess(new Rbf(1, 1), 0.1).Fit([0, 1], [1, 2]);

        var error = Assert.Throws<ArgumentException>("x", () => posterior.Predict([0, 1, 2, 3]));

        Assert.Contains("one point, and the number of inputs is 1, but the length of x is 4", error.Message);
        Assert.Contains("use PredictJoint", error.Message);
    }

    [Fact]
    public void Fit_WhenAKernelOrMeanOfYourOwnReadsOneInput_NeverIgnoresTheSecond()
    {
        var x = Matrix<double>.From([[0, 0], [1, 1]]);
        var kernel = new GaussianProcess(new LineThroughZero(), 0.1);
        var part = new GaussianProcess(new Rbf([1, 1], 1) + new LineThroughZero() * new Rbf([1, 1], 1), 0.1);
        var both = new GaussianProcess(new LineThroughZero().On(0..2), 0.1);
        var mean = new GaussianProcess(new Rbf([1, 1], 1), 0.1, new FirstInput());
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(1e-5, 10));

        Assert.All(new[] { kernel, part, both, mean }, model =>
        {
            Assert.Contains("InputCount", Assert.Throws<ArgumentException>(() => model.Fit(x, [1, 2])).Message);
            Assert.Contains("InputCount", Assert.Throws<ArgumentException>(() => model.Prior(x)).Message);
            Assert.Contains(
                "InputCount", Assert.Throws<ArgumentException>(() => trainer.Train(x, [1, 2], model)).Message);
        });
    }

    [Fact]
    public void PredictJoint_WhenThereAreTwoInputs_AgreesWithEachPrediction()
    {
        var model = new GaussianProcess(new Rbf([1, 2], 1) + new Periodic(1, 3, 1).On(0), 0.1, new ConstantMean(3));
        var posterior = model.Fit(Matrix<double>.From([[0, 1], [0.4, -1], [1.1, 0.3]]), [1, 2, 0.5]);
        var points = Matrix<double>.From([[0.2, 0.5], [2, -1]]);

        var joint = posterior.PredictJoint(points);

        for (var i = 0; i < points.Rows; i++)
        {
            var expected = posterior.Predict(points.Row(i));
            Assert.Equal(expected.Mean, joint.Mean[i], precision: 13);
            Assert.Equal(expected.Variance, joint.Covariance[i, i], precision: 13);
        }

        // before any observations, the curve is spread around its mean of 3
        Assert.Equal([3, 3], model.Prior(points).Mean.ToArray());
        Assert.Equal(2, model.Prior(points).Covariance[0, 0], precision: 14);
    }

    [Fact]
    public void Prior_WhenKernelTakesTwoInputs_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() => _model.Prior([0, 1]));
    }

    [Fact]
    public void Fit_WhenXAndYLengthsDiffer_ThrowsArgumentException()
    {
        var x = Matrix<double>.From([[0, 0], [1, 1]]);
        var exception = Assert.Throws<ArgumentException>(() => _model.Fit(x, [1, 2, 3, 4]));

        Assert.Equal("x has 2 observations, but y has 4 (Parameter 'y')", exception.Message);
    }

    [Fact]
    public void Fit_WhenTableHasNoColumns_ThrowsAskingForAnInput()
    {
        var exception = Assert.Throws<ArgumentException>("x", () => _model.Fit(new Matrix<double>(2, 0), [1, 2]));

        Assert.Contains("At least one input", exception.Message);
    }

    [Fact]
    public void Fit_WhenAnInputIsNotFinite_ThrowsNamingTheRow()
    {
        var x = Matrix<double>.From([[0, 0], [1, double.NaN]]);
        var exception = Assert.Throws<ArgumentException>("x", () => _model.Fit(x, [1, 2]));

        Assert.Contains("x[1] is 1, NaN,", exception.Message);
        var posterior = _model.Fit(Matrix<double>.From([[0, 0]]), [1]);
        Assert.Throws<ArgumentException>("x", () => posterior.Predict([double.NaN, 0]));
    }

    /// <summary>A mean that forgets to say that there could be more inputs than the first.</summary>
    private sealed class FirstInput : IMeanFunction
    {
        public double At(ReadOnlySpan<double> x) => x[0];
    }
}
