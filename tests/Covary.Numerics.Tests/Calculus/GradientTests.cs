using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Calculus;

public class GradientTests
{
    [Fact]
    public void At_WhenFunctionHasTwoInputs_MatchesHandWorking()
    {
        // f = x^2 * y + y at (3, 4) is 36 + 4 = 40
        // its partial derivatives are 2 * x * y = 24 along x, and x^2 + 1 = 10 along y
        var (value, gradient) = Gradient.At(p => p[0] * p[0] * p[1] + p[1], Vector<double>.From([3, 4]));

        Assert.Equal(40, value);
        Assert.Equal([24, 10], gradient.AsSpan().ToArray());
    }

    [Fact]
    public void At_WhenFunctionIsASumOfSquares_MatchesTheMatrixFormula()
    {
        // f = |X * w - y|^2 has gradient 2 * X^T * (X * w - y)
        // X * w = (3, 5, 7), so the errors are (2, 3, 3) and the gradient is 2 * (2 + 3 + 3, 0 + 3 + 6)
        var x = Matrix<Dual>.From([[1, 0], [1, 1], [1, 2]]);
        var y = Vector<Dual>.From([1, 2, 4]);

        var (value, gradient) = Gradient.At(w =>
        {
            var errors = x * w - y;
            return errors.Dot(errors);
        }, Vector<double>.From([3, 2]));

        Assert.Equal(22, value);
        Assert.Equal([16, 18], gradient.AsSpan().ToArray());
    }

    [Fact]
    public void At_WhenAnInputDoesNotMatter_GivesItNoDerivative()
    {
        // root(x) is infinitely steep at 0, but that says nothing about y
        var (value, gradient) = Gradient.At(p => Dual.Sqrt(p[0]) + p[1], Vector<double>.From([0, 5]));

        Assert.Equal(5, value);
        Assert.Equal([double.PositiveInfinity, 1], gradient.AsSpan().ToArray());
    }

    [Fact]
    public void At_RunsTheFunctionOnceForEachInput()
    {
        var runs = 0;

        Gradient.At(p =>
        {
            runs++;
            return p[0];
        }, new Vector<double>(3));

        Assert.Equal(3, runs);
    }

    [Fact]
    public void At_WhenGivenToBfgs_FindsTheMinimumOfRosenbrock()
    {
        // the same start and target as in BfgsTests, where the gradient is written by hand
        static Dual Rosenbrock(Vector<Dual> p) => 100 * Dual.Pow(p[1] - p[0] * p[0], 2) + Dual.Pow(1 - p[0], 2);

        var result = new Bfgs<double>(1e-8, 100).Minimize(
            p => Gradient.At(Rosenbrock, p), Vector<double>.From([-1.2, 1]));

        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1, result.Position[0], precision: 7);
        Assert.Equal(1, result.Position[1], precision: 7);
    }

    [Fact]
    public void At_WhenAnOptimizerStepsWhereThereIsNoValue_LetsItShortenTheStep()
    {
        // x - log(x) has its minimum at 1 and no value below 0. From 4, Bfgs jumps below 0 on its second step
        var positions = new List<double>();

        var result = new Bfgs<double>(1e-7, 50).Minimize(p =>
        {
            positions.Add(p[0]);
            return Gradient.At(x => x[0] - Dual.Log(x[0]), p);
        }, Vector<double>.From([4]));

        Assert.Contains(positions, x => x < 0);
        Assert.Equal(TerminationReason.Converged, result.Reason);
        Assert.Equal(1, result.Position[0], precision: 6);
    }

    [Fact]
    public void At_WhenThereAreNoInputs_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>("point", () => Gradient.At(_ => 1, new Vector<double>(0)));
    }

    [Fact]
    public void At_WhenFunctionIsNull_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>("f", () => Gradient.At(null!, new Vector<double>(1)));
    }
}
