using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization;

/// <summary>What has to be true of every optimiser that uses gradients.</summary>
public class GradientOptimizerTests
{
    private static readonly IGradientOptimizer<double>[] Optimizers =
    [
        new GradientDescent<double>(0.1, 1e-6, 5),
        new Adam<double>(0.1, 1e-6, 5),
        new Bfgs<double>(1e-6, 5),
        new LimitedMemoryBfgs<double>(1e-6, 5)
    ];

    [Fact]
    public void Minimize_WhenObjectiveReusesItsGradientVector_KeepsTheRightGradient()
    {
        var shared = new Vector<double>(2);

        Evaluation<double> Reusing(Vector<double> point)
        {
            var evaluation = Bowl(point);
            evaluation.Gradient.AsSpan().CopyTo(shared.AsWritableSpan());
            return evaluation with { Gradient = shared };
        }

        Assert.All(Optimizers, optimizer =>
        {
            var result = optimizer.Minimize(Reusing, Start);
            Reusing(Vector<double>.From([100, 100])); // must not reach the finished result

            AssertSame(optimizer.Minimize(Bowl, Start), result);
        });
    }

    [Fact]
    public void Minimize_WhenObjectiveChangesItsPosition_ContinuesFromTheRightOne()
    {
        // such as an objective that turns log settings into settings in place
        static Evaluation<double> Changing(Vector<double> point)
        {
            var evaluation = Bowl(point);
            point[0] = Math.Exp(point[0]);
            return evaluation;
        }

        Assert.All(Optimizers, optimizer =>
            AssertSame(optimizer.Minimize(Bowl, Start), optimizer.Minimize(Changing, Start)));
    }

    [Fact]
    public void Minimize_WhenItStartsNearTheTopOfAHill_FindsTheNearestValley()
    {
        // the first step goes down from 3 to 1. The slope is steeper there, so no curvature is known that they can use
        // it is 1000 * sin(1) = 841, and a step that long would jump over more than 100 valleys
        IGradientOptimizer<double>[] optimizers =
            [new Bfgs<double>(1e-6, 100), new LimitedMemoryBfgs<double>(1e-6, 100)];

        Assert.All(optimizers, optimizer =>
        {
            var result = optimizer.Minimize(
                p => new Evaluation<double>(-1000 * Math.Cos(p[0]), [1000 * Math.Sin(p[0])]), [3]);

            Assert.Equal(TerminationReason.Converged, result.Reason);
            Assert.Equal(0, result.Position[0], 1e-6);
        });
    }

    [Fact]
    public void Minimize_WhenAStepReachesASingularCovariance_ShortensTheStep()
    {
        // which correlation r suits the readings (1, 0.9) and (0, root(0.19)) best? Their products add up to
        // [1, 0.9; 0.9, 1], so it is 0.9. The first step from 0 goes to 1, where the covariance is singular
        static Evaluation<double> Objective(Vector<double> point) => Gradient.ByReverseMode(p =>
        {
            var cholesky = VariableMatrix.CreateSymmetric(2, p, (r, i, j) => i == j ? 1 : r[0]).Cholesky();
            Vector<double> first = [1, 0.9], second = [0, Math.Sqrt(0.19)];
            return cholesky.LogDeterminant + cholesky.Solve(first).Dot(first) + cholesky.Solve(second).Dot(second);
        }, point);

        IGradientOptimizer<double>[] optimizers =
            [new Bfgs<double>(1e-8, 100), new LimitedMemoryBfgs<double>(1e-8, 100)];
        foreach (var optimizer in optimizers)
        {
            var result = optimizer.Minimize(Objective, [0.0]);

            Assert.Equal(TerminationReason.Converged, result.Reason);
            Assert.Equal(0.9, result.Position[0], 1e-9);
            Assert.Throws<CalculationException>(() => optimizer.Minimize(Objective, [1.0]));
        }
    }

    [Fact]
    public void Minimize_WhenTheSquareOfTheGradientIsZero_DoesNotSayConverged()
    {
        // f = 1e-170 * x has no minimum. Its slope is above the tolerance, but 1e-340 rounds to 0
        IGradientOptimizer<double>[] optimizers =
        [
            new GradientDescent<double>(0.1, 1e-200, 5),
            new Adam<double>(0.1, 1e-200, 5),
            new Bfgs<double>(1e-200, 5),
            new LimitedMemoryBfgs<double>(1e-200, 5)
        ];

        Assert.All(optimizers, optimizer =>
        {
            var result = optimizer.Minimize(
                p => new Evaluation<double>(1e-170 * p[0], Vector<double>.From([1e-170])), Vector<double>.From([1]));

            Assert.NotEqual(TerminationReason.Converged, result.Reason);
        });
    }

    [Fact]
    public void Minimize_WhenObjectiveIsNull_ThrowsArgumentNullException()
    {
        Assert.All(Optimizers, optimizer =>
            Assert.Throws<ArgumentNullException>("objective", () => optimizer.Minimize(null!, Start)));
    }

    [Fact]
    public void Minimize_WhenStartIsEmpty_ThrowsArgumentException()
    {
        // with nothing to move, the gradient has a norm of 0, and that would count as a minimum
        Assert.All(Optimizers, optimizer =>
            Assert.Throws<ArgumentException>("initial", () => optimizer.Minimize(Bowl, [])));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Minimize_WhenStartIsNotFinite_ThrowsArgumentException(double value)
    {
        // this objective ignores its input, so its gradient of 0 would count as a minimum at NaN
        Assert.All(Optimizers, optimizer =>
        {
            var error = Assert.Throws<ArgumentException>("initial", () => optimizer.Minimize(
                p => new Evaluation<double>(1, new Vector<double>(p.Length)), [3, value]));
            Assert.StartsWith("initial[1] is ", error.Message);
        });
    }

    [Fact]
    public void Minimize_WhenStartIsAnArray_LeavesItAsItWas()
    {
        double[] start = [3, -2];

        Assert.All(Optimizers, optimizer =>
            AssertSame(optimizer.Minimize(Bowl, Start), optimizer.Minimize(Bowl, start)));
        Assert.Equal([3, -2], start);
    }

    private static Vector<double> Start => Vector<double>.From([3, -2]);

    // f = (x^2 + 4 * y^2) / 2, so g = (x, 4y)
    private static Evaluation<double> Bowl(Vector<double> point) => new(
        (point[0] * point[0] + 4 * point[1] * point[1]) / 2,
        Vector<double>.From([point[0], 4 * point[1]]));

    private static void AssertSame(OptimizationResult<double> expected, OptimizationResult<double> actual)
    {
        Assert.Equal(expected.Position.AsSpan().ToArray(), actual.Position.AsSpan().ToArray());
        Assert.Equal(expected.Gradient!.AsSpan().ToArray(), actual.Gradient!.AsSpan().ToArray());
        Assert.Equal(expected.Value, actual.Value);
    }
}
