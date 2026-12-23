using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses.Tests;

public class NegativeLogMarginalLikelihoodTests
{
    private readonly GaussianProcess _model = new(new Rbf(1, 1), 0.1);

    [Fact]
    public void Evaluate_WhenMeanIsFixed_ScoresResidualsAtSuppliedSettings()
    {
        var model = new GaussianProcess(new Rbf(1, 1), 0.1, new LinearMean(2, 3));
        var objective = new NegativeLogMarginalLikelihood(model, Matrix<double>.FromColumns([0, 1]), [4, 5]);
        var candidate = new GaussianProcess(new Rbf(0.5, 2), 0.25);
        var expected = candidate.Fit([0, 1], [1, 0]);

        var result = objective.Evaluate(candidate.LogSettings);

        Assert.Equal(-expected.LogMarginalLikelihood, result.Value, precision: 12);
        var gradient = expected.ScoreGradient();
        Assert.Equal(gradient.Length, result.Gradient.Length);
        for (var i = 0; i < gradient.Length; i++)
        {
            Assert.Equal(-gradient[i], result.Gradient[i], precision: 12);
        }
    }

    [Fact]
    public void Evaluate_AgreesWithReverseModeThroughTheCovariance()
    {
        // the same likelihood, written with the covariance of the readings, and no gradient by hand
        var random = new Random(1);
        var x = Matrix<double>.Create(30, 2, (_, _) => random.NextDouble());
        var y = Vector<double>.Create(30, i => Math.Sin(6 * x[i, 0]) + x[i, 1] + 0.1 * random.NextDouble());
        var model = new GaussianProcess(new Rbf([0.3, 0.8], 1.5), 0.05);

        var (value, gradient) = Gradient.ByReverseMode(logs =>
        {
            var weights = (-2 * logs[..2]).Map(Dual.Exp);
            var curve = VariableMatrix.SquaredDistances(x, x, weights).Map(square => Dual.Exp(-square / 2));
            var cholesky = (Variable.Exp(logs[2]) * curve).AddToDiagonal(Variable.Exp(logs[3])).Cholesky();
            return (cholesky.Solve(y).Dot(y) + cholesky.LogDeterminant + y.Length * Math.Log(2 * Math.PI)) / 2;
        }, model.LogSettings);

        var result = new NegativeLogMarginalLikelihood(model, x, y).Evaluate(model.LogSettings);
        Assert.Equal(result.Value, value, 1e-11);
        for (var i = 0; i < gradient.Length; i++) Assert.Equal(result.Gradient[i], gradient[i], 1e-11);
    }

    [Fact]
    public void Constructor_WhenXAndYLengthsDiffer_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(
            () => new NegativeLogMarginalLikelihood(_model, Matrix<double>.FromColumns([0, 1]), [1]));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    [InlineData(4)]
    public void Evaluate_WhenSettingCountIsWrong_ThrowsArgumentException(int count)
    {
        var objective = new NegativeLogMarginalLikelihood(_model, Matrix<double>.FromColumns([0]), [1]);

        Assert.Throws<ArgumentException>(() => objective.Evaluate(new Vector<double>(count)));
    }

    [Theory]
    [InlineData(0, 0, 1000)] // noise overflows
    [InlineData(0, 0, -1000)] // noise underflows to 0
    [InlineData(0, 0, double.NaN)]
    [InlineData(0, 1000, 0)] // variance overflows
    [InlineData(0, -1000, 0)] // variance underflows to 0
    [InlineData(1000, 0, 0)] // length scale overflows
    [InlineData(-1000, 0, 0)] // length scale underflows to 0
    public void Evaluate_WhenSettingsCannotBeFitted_ReturnsNaN(
        double logLengthScale,
        double logVariance,
        double logNoise)
    {
        var objective = new NegativeLogMarginalLikelihood(_model, Matrix<double>.FromColumns([0, 1]), [1, 2]);

        var result = objective.Evaluate(Vector<double>.From([logLengthScale, logVariance, logNoise]));

        Assert.Equal(double.NaN, result.Value);
        Assert.Equal([double.NaN, double.NaN, double.NaN], result.Gradient.AsSpan().ToArray());
    }

    [Fact]
    public void Evaluate_WhenGivenWorkedExample_ReturnsNegativeLogMarginalLikelihood()
    {
        var objective = new NegativeLogMarginalLikelihood(_model, Matrix<double>.FromColumns([0, 1]), [1, 2]);

        var result = objective.Evaluate(Vector<double>.From([0, 0, Math.Log(0.1)]));

        // minus the score worked out in GaussianProcessTests
        Assert.Equal(3.577042552783, result.Value, precision: 10);
    }

    [Fact]
    public void Evaluate_WhenGivenWorkedExample_ReturnsNegativeScoreGradient()
    {
        var objective = new NegativeLogMarginalLikelihood(_model, Matrix<double>.FromColumns([0, 1]), [1, 2]);

        var result = objective.Evaluate(Vector<double>.From([0, 0, Math.Log(0.1)]));

        // minus the gradient worked out in PosteriorTests
        Assert.Equal(3, result.Gradient.Length);
        Assert.Equal(-0.282763327781, result.Gradient[0], precision: 10);
        Assert.Equal(-0.775779878085, result.Gradient[1], precision: 10);
        Assert.Equal(-0.049301655030, result.Gradient[2], precision: 10);
    }

    [Fact]
    public void Evaluate_WhenSettingsDifferFromOriginalKernel_UsesSuppliedLogSettings()
    {
        var x = Matrix<double>.FromColumns([0, 0.4, 1.1, 3, 3.2]);
        var objective = new NegativeLogMarginalLikelihood(_model, x, [1, -2, 0.5, 4, 3]);
        var settings = Vector<double>.From([Math.Log(1.5), Math.Log(2), Math.Log(0.3)]);

        var result = objective.Evaluate(settings);

        // minus the score that scikit-learn gives for these observations and settings
        Assert.Equal(16.768998358359, result.Value, precision: 10);
    }

    [Fact]
    public void Evaluate_WhenEachSettingIsNudged_ReturnsMatchingGradient()
    {
        var objective = new NegativeLogMarginalLikelihood(
            _model, Matrix<double>.FromColumns([0, 0.5, 2]), [1, -2, 0.5]);
        var settings = Vector<double>.From([Math.Log(0.7), Math.Log(2), Math.Log(0.2)]);

        GradientCheck.MatchesNudges(
            logs => objective.Evaluate(logs).Value,
            settings,
            objective.Evaluate(settings).Gradient);
    }

    [Fact]
    public void Evaluate_WhenLocationsCoincide_ReturnsFiniteValueAndZeroLengthScaleGradient()
    {
        var objective = new NegativeLogMarginalLikelihood(_model, Matrix<double>.FromColumns([2, 2]), [1, 3]);

        var result = objective.Evaluate(Vector<double>.From([0, 0, Math.Log(0.1)]));

        Assert.True(double.IsFinite(result.Value));
        Assert.True(double.IsFinite(result.Gradient.Norm));
        Assert.Equal(0, result.Gradient[0]);
    }

    [Fact]
    public void Evaluate_WhenInputsChange_UsesOriginalObservationsAndLeavesSettingsUnchanged()
    {
        var x = Matrix<double>.FromColumns([0, 1]);
        double[] y = [1, 2];
        var objective = new NegativeLogMarginalLikelihood(_model, x, y);
        var settings = Vector<double>.From([0, 0, Math.Log(0.1)]);
        x[1, 0] = 10;
        y[0] = -5;

        var result = objective.Evaluate(settings);

        Assert.Equal(3.577042552783, result.Value, precision: 10);
        Assert.Equal([0, 0, Math.Log(0.1)], settings.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenGivenOneSmallStep_ReducesNegativeLogMarginalLikelihood()
    {
        var objective = new NegativeLogMarginalLikelihood(_model, Matrix<double>.FromColumns([0, 1]), [1, 2]);
        var initial = Vector<double>.From([0, 0, Math.Log(0.1)]);
        var before = objective.Evaluate(initial);
        var optimizer = new GradientDescent<double>(0.01, 1e-8, 1);

        var result = optimizer.Minimize(objective.Evaluate, initial);

        Assert.Equal(1, result.Iterations);
        Assert.True(result.Value < before.Value);
    }

    [Theory]
    [InlineData(1e3)]
    [InlineData(1e6)]
    public void Minimize_WhenLearningRateIsTooLarge_ReturnsNumericalFailure(double learningRate)
    {
        var objective = new NegativeLogMarginalLikelihood(_model, Matrix<double>.FromColumns([0, 1]), [1, 2]);
        var optimizer = new GradientDescent<double>(learningRate, 1e-8, 100);

        var result = optimizer.Minimize(objective.Evaluate, Vector<double>.From([0, 0, Math.Log(0.1)]));

        Assert.Equal(TerminationReason.NumericalFailure, result.Reason);
    }
}
