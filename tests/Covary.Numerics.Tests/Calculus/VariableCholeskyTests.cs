using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class VariableCholeskyTests
{
    [Fact]
    public void LogDeterminant_WhenAMatrixIsTwoByTwo_MatchesHandWorking()
    {
        // for [a, b; b, c] it is log(a * c - b^2), with the derivatives c, -2b and a, each divided by a * c - b^2 = 5
        var (value, gradient) = Gradient.ByReverseMode(
            p => p.At([0, 1, 1, 2]).ToMatrix(2, 2).Cholesky().LogDeterminant, [2, 1, 3]);

        Assert.Equal(Math.Log(5), value, 1e-15);
        AssertClose([0.6, -0.4, 0.4], gradient, 1e-15);
    }

    [Fact]
    public void Solve_WhenThereIsOneNumber_MatchesHandWorking()
    {
        // 6 / 2 = 3 changes by -6 / 2^2 for each 1 of the 2, and by 1/2 for each 1 of the 6
        var (value, gradient) = Gradient.ByReverseMode(
            p => p[..1].ToMatrix(1, 1).Cholesky().Solve(p[1..]).Sum(), [2, 6]);

        Assert.Equal(3, value, 1e-15);
        AssertClose([-1.5, 0.5], gradient, 1e-15);
    }

    [Fact]
    public void Lower_WhenThereIsOneNumber_IsItsRoot()
    {
        var (value, gradient) = Gradient.ByReverseMode(p => p.ToMatrix(1, 1).Cholesky().Lower.Sum(), [4]);

        Assert.Equal(2, value);
        AssertClose([0.25], gradient, 1e-15);
    }

    [Fact]
    public void EveryAnswer_MatchesDualNumbersAndEstimates()
    {
        // A = C * C^T + I, and the right-hand sides depend on the same settings
        AssertMatches((cholesky, _) => cholesky.LogDeterminant,
            (lower, _) => 2 * (Dual.Log(lower[0, 0]) + Dual.Log(lower[1, 1]) + Dual.Log(lower[2, 2])));
        AssertMatches((cholesky, _) => Weighted(cholesky.Lower), (lower, _) => Weighted(lower));
        AssertMatches((cholesky, c) => Weighted(cholesky.SolveLower(c)), (lower, c) => Weighted(SolveLower(lower, c)));
        AssertMatches((cholesky, c) => cholesky.Solve(c.ColumnSums()).Dot(Vector<double>.From([1, 10, 100])),
            (lower, c) =>
            {
                // x . w = b . (A^-1 * w) = (L^-1 * b) . (L^-1 * w)
                var b = Matrix<Dual>.Create(3, 1, (i, _) => c[0, i] + c[1, i] + c[2, i]);
                var w = Matrix<Dual>.Create(3, 1, (i, _) => Math.Pow(10, i));
                return (SolveLower(lower, b).Transpose() * SolveLower(lower, w))[0, 0];
            });

        // both answers in one calculation, so that L gets derivatives from two places
        AssertMatches((cholesky, c) => cholesky.LogDeterminant * Weighted(cholesky.SolveLower(cholesky.Lower + c)),
            (lower, c) => 2 * (Dual.Log(lower[0, 0]) + Dual.Log(lower[1, 1]) + Dual.Log(lower[2, 2]))
                * Weighted(SolveLower(lower, lower + c)));

        static Matrix<Dual> SolveLower(Matrix<Dual> lower, Matrix<Dual> b)
        {
            var z = new Matrix<Dual>(b.Rows, b.Columns);
            for (var j = 0; j < b.Columns; j++)
            {
                for (var i = 0; i < b.Rows; i++)
                {
                    var rest = b[i, j];
                    for (var k = 0; k < i; k++) rest -= lower[i, k] * z[k, j];
                    z[i, j] = rest / lower[i, i];
                }
            }

            return z;
        }
    }

    [Fact]
    public void SolveAndLower_WhenEntriesMirrorEachOther_GiveThemTheSameDerivative()
    {
        AssertMirrored(p => p.ToMatrix(2, 2).Cholesky().Solve(Vector<double>.From([1, 2]))[0]);
        AssertMirrored(p => p.ToMatrix(2, 2).Cholesky().Lower.At([1]).Sum());

        static void AssertMirrored(Func<VariableVector, Variable> f)
        {
            var (_, gradient) = Gradient.ByReverseMode(f, [2, 1, 1, 3]);

            Assert.NotEqual(0, gradient[1]);
            Assert.Equal(gradient[1], gradient[2], 1e-15);
        }
    }

    [Fact]
    public void Solve_WhenALaterStepHasNoDerivative_GivesNaN()
    {
        // the root of 0 is infinitely steep, and 0 times that is NaN
        var (value, gradient) = Gradient.ByReverseMode(
            p => 0 * p.ToMatrix(1, 1).Cholesky().Solve(Vector<double>.From([0])).Map(Dual.Sqrt).Sum(), [2]);

        Assert.Equal(0, value);
        Assert.Equal(double.NaN, gradient[0]);
    }

    [Fact]
    public void Solve_WhenARightHandSideIsNotFinite_SaysThatThereIsNoAnswer()
    {
        double[] infinite = [double.PositiveInfinity];

        Assert.Throws<CalculationException>(() => Gradient.ByReverseMode(
            b => VariableMatrix.CreateSymmetric(1, b, (_, _, _) => 1).Cholesky().Solve(b).Sum(), infinite));
        Assert.Throws<CalculationException>(() => Gradient.ByReverseMode(
            b => VariableMatrix.CreateSymmetric(1, b, (_, _, _) => 1).Cholesky().SolveLower(b.ToMatrix(1, 1)).Sum(),
            infinite));
    }

    [Fact]
    public void Cholesky_WhenThereIsNoAnswer_SaysWhy()
    {
        AssertThrows<CalculationException>([1, 2, 2, 1], "not positive definite");
        AssertThrows<CalculationException>([1, 1, 1, 1 + 1e-15], "to within rounding");
        AssertThrows<CalculationException>([double.PositiveInfinity, 0, 0, 1], "not finite");
        AssertThrows<ArgumentException>([2, 1, 0, 3], "not symmetric");

        static void AssertThrows<TException>(double[] entries, string message) where TException : Exception =>
            Assert.Contains(message, Assert.Throws<TException>(
                () => Gradient.ByReverseMode(p => p.ToMatrix(2, 2).Cholesky().LogDeterminant, entries)).Message);
    }

    /// <summary>Weighs the entries of the lower triangle, so that a derivative in the wrong place shows.</summary>
    private static Variable Weighted(VariableMatrix a) =>
        a.PointwiseMultiply(Matrix<double>.Create(a.Rows, a.Columns, Weight)).Sum();

    private static Dual Weighted(Matrix<Dual> a)
    {
        var sum = new Dual(0, 0);
        for (var i = 0; i < a.Rows; i++)
        {
            for (var j = 0; j < a.Columns; j++) sum += Weight(i, j) * a[i, j];
        }

        return sum;
    }

    private static double Weight(int i, int j) => 1 + 3 * i + 0.7 * j * j;

    private static void AssertMatches(
        Func<VariableCholesky, VariableMatrix, Variable> f, Func<Matrix<Dual>, Matrix<Dual>, Dual> withDual)
    {
        double[] point = [0.7, 1.3, -0.4, 0.2, -0.9, 0.5];

        var (value, gradient) = Gradient.ByReverseMode(p =>
        {
            var c = p.ToLowerTriangle(3);
            return f((c * c.Transpose()).AddToDiagonal(1).Cholesky(), c);
        }, point);

        Dual WithDual(Vector<Dual> p)
        {
            var c = Matrix<Dual>.Create(3, 3, (i, j) => j <= i ? p[i * (i + 1) / 2 + j] : 0);
            return withDual(Lower(c * c.Transpose() + Matrix<Dual>.Identity(3)), c);
        }

        var expected = Gradient.At(WithDual, point);
        Assert.Equal(expected.Value, value, 1e-12 * (1 + Math.Abs(value)));
        for (var k = 0; k < point.Length; k++)
        {
            Assert.Equal(expected.Gradient[k], gradient[k], 1e-12 * (1 + Math.Abs(gradient[k])));

            var estimate = Derivative.At(x =>
                WithDual(Vector<Dual>.Create(6, i => i == k ? x : point[i])).Value, point[k], largestStep: 0.2);
            Assert.Equal(estimate, gradient[k], 1e-8 * (1 + Math.Abs(estimate)));
        }
    }

    /// <summary>The Cholesky factor from its definition, for [4, 2; 2, 10] it is [2, 0; 1, 3].</summary>
    private static Matrix<Dual> Lower(Matrix<Dual> a)
    {
        var lower = new Matrix<Dual>(a.Rows, a.Rows);
        for (var i = 0; i < a.Rows; i++)
        {
            for (var j = 0; j <= i; j++)
            {
                var rest = a[i, j];
                for (var k = 0; k < j; k++) rest -= lower[i, k] * lower[j, k];
                lower[i, j] = i == j ? Dual.Sqrt(rest) : rest / lower[j, j];
            }
        }

        return lower;
    }

    private static void AssertClose(double[] expected, Vector<double> actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], tolerance);
    }
}
