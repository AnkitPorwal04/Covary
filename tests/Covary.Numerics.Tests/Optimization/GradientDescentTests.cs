using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization;

public class GradientDescentTests
{
    [Fact]
    public void Minimize_WhenGivenOneIteration_ReturnsUpdatedPositionAndEvaluation()
    {
        // the gradient at (0, 0) is (-6, 4), so a tenth of it leads to (0.6, -0.4), where f = 2.4^2 + 1.6^2 = 8.32
        var optimizer = new GradientDescent<double>(0.1, 1e-6, 1);

        var result = optimizer.Minimize(Quadratic, new Vector<double>(2));

        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
        Assert.Equal(1, result.Iterations);
        Assert.Equal(0.6, result.Position[0], precision: 12);
        Assert.Equal(-0.4, result.Position[1], precision: 12);
        Assert.Equal(8.32, result.Value, precision: 12);
        Assert.Equal(-4.8, result.Gradient![0], precision: 12);
        Assert.Equal(3.2, result.Gradient![1], precision: 12);
    }

    [Fact]
    public void Minimize_WhenGivenSeveralSteps_EvaluatesEachPositionOnce()
    {
        // a step is 0.25 * 2 * (3 - x), which is half of the way to 3
        var optimizer = new GradientDescent<double>(0.25, 1e-6, 3);
        var positions = new List<double>();

        Evaluation<double> Evaluate(Vector<double> point)
        {
            positions.Add(point[0]);
            return Quadratic(point);
        }

        optimizer.Minimize(Evaluate, new Vector<double>(2));

        Assert.Equal([0, 1.5, 2.25, 2.625], positions);
    }

    [Fact]
    public void Minimize_WhenLastStepReachesMinimum_ReturnsConverged()
    {
        var optimizer = new GradientDescent<double>(0.5, 1e-6, 1);

        var result = optimizer.Minimize(Quadratic, new Vector<double>(2));

        Assert.Equal(1, result.Iterations);
        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal([3, -2], result.Position.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenGivenQuadratic_FindsMinimum()
    {
        IGradientOptimizer<double> optimizer = new GradientDescent<double>(0.1, 1e-8, 200);

        var result = optimizer.Minimize(Quadratic, Vector<double>.From([-1, 4]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.InRange(result.Iterations, 1, 200);
        Assert.Equal(3, result.Position[0], precision: 7);
        Assert.Equal(-2, result.Position[1], precision: 7);
        Assert.True(result.Gradient!.Norm <= 1e-8);
    }

    [Fact]
    public void Minimize_WhenGivenSinglePrecisionObjective_FindsMinimum()
    {
        var optimizer = new GradientDescent<float>(0.5f, 1e-5f, 10);

        var result = optimizer.Minimize(p => new Evaluation<float>(p.SquaredNorm, 2f * p),
            Vector<float>.From([2, -1, 3]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1, result.Iterations);
        Assert.Equal(0f, result.Value);
    }

    [Fact]
    public void Minimize_WhenNoIterationsAllowed_EvaluatesInitialPosition()
    {
        var optimizer = new GradientDescent<double>(0.1, 1e-6, 0);

        var result = optimizer.Minimize(Quadratic, new Vector<double>(2));

        Assert.Equal(TerminationReason.MaximumIterations, result.Reason);
        Assert.Equal(0, result.Iterations);
        Assert.Equal([0, 0], result.Position.AsSpan().ToArray());
        Assert.Equal(13, result.Value);
        Assert.Equal([-6, 4], result.Gradient!.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenStartingAtMinimum_ReturnsZeroIterations()
    {
        var optimizer = new GradientDescent<double>(0.1, 1e-6, 100);

        var result = optimizer.Minimize(Quadratic, Vector<double>.From([3, -2]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0, result.Iterations);
        Assert.Equal(0, result.Value);
    }

    [Fact]
    public void Minimize_WhenGradientNormEqualsToleranceAndBudgetIsZero_ReturnsConverged()
    {
        var optimizer = new GradientDescent<double>(0.1, 5, 0);

        var result = optimizer.Minimize(Quadratic, Vector<double>.From([4.5, 0]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(0, result.Iterations);
    }

    [Fact]
    public void Minimize_WhenGivenInitialVector_LeavesInputUnchanged()
    {
        var optimizer = new GradientDescent<double>(0.1, 1e-6, 5);
        var initial = Vector<double>.From([1, 2]);

        optimizer.Minimize(Quadratic, initial);

        Assert.Equal([1, 2], initial.AsSpan().ToArray());
    }

    [Fact]
    public void Minimize_WhenInitialVectorChangesAfterwards_LeavesResultUnchanged()
    {
        var optimizer = new GradientDescent<double>(0.1, 1e-6, 0);
        var initial = Vector<double>.From([1, 2]);

        var result = optimizer.Minimize(Quadratic, initial);
        initial[0] = 100;

        Assert.Equal(0, result.Iterations);
        Assert.Equal([1, 2], result.Position.AsSpan().ToArray());
    }

    [Theory]
    [InlineData(double.NaN, 0)]
    [InlineData(double.NegativeInfinity, 1)]
    [InlineData(1, double.NaN)]
    [InlineData(1, double.PositiveInfinity)]
    public void Minimize_WhenEvaluationIsNotFinite_ReturnsNumericalFailure(double value, double gradient)
    {
        var optimizer = new GradientDescent<double>(0.1, 1e-6, 5);

        var result = optimizer.Minimize(_ => new Evaluation<double>(value, Vector<double>.From([gradient])),
            new Vector<double>(1));

        Assert.Equal(TerminationReason.NumericalFailure, result.Reason);
        Assert.Equal(0, result.Iterations);
    }

    [Fact]
    public void Minimize_WhenLastEvaluationIsNotFinite_ReturnsNumericalFailure()
    {
        var optimizer = new GradientDescent<double>(1, 1e-6, 1);

        var result = optimizer.Minimize(p => new Evaluation<double>(Math.Log(p[0]),
            Vector<double>.From([1 / p[0]])), Vector<double>.From([1]));

        Assert.Equal(TerminationReason.NumericalFailure, result.Reason);
        Assert.Equal(1, result.Iterations);
        Assert.Equal(0, result.Position[0]);
    }

    [Fact]
    public void Minimize_WhenGradientLengthDiffers_ThrowsArgumentException()
    {
        var optimizer = new GradientDescent<double>(0.1, 1e-6, 5);

        Assert.Throws<ArgumentException>("objective", () =>
            optimizer.Minimize(_ => new Evaluation<double>(1, new Vector<double>(1)), new Vector<double>(2)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenLearningRateIsInvalid_ThrowsArgumentOutOfRangeException(double rate)
    {
        Assert.Throws<ArgumentOutOfRangeException>("learningRate", () => new GradientDescent<double>(rate, 1e-6, 100));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Constructor_WhenToleranceIsInvalid_ThrowsArgumentOutOfRangeException(double tolerance)
    {
        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => new GradientDescent<double>(0.1, tolerance, 100));
    }

    [Fact]
    public void Constructor_WhenMaximumIterationsIsNegative_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("maxIterations", () => new GradientDescent<double>(0.1, 1e-6, -1));
    }

    private static Evaluation<double> Quadratic(Vector<double> point)
    {
        // f = (x - 3)^2 + (y + 2)^2, with its minimum at (3, -2)
        var (x, y) = (point[0], point[1]);

        return new Evaluation<double>(
            (x - 3) * (x - 3) + (y + 2) * (y + 2),
            Vector<double>.From([2 * (x - 3), 2 * (y + 2)]));
    }
}
