using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.HotPlate;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class ConjugateGradientTests
{
    private static readonly ConjugateGradient<double> Solver = new(1e-10, 1000);

    [Theory]
    [InlineData(0, 0, 0, 1)]
    [InlineData(1, 0.5, 0, 0.5)]
    [InlineData(2, 2 / 3.0, -1 / 3.0, 0)]
    public void Solve_WhenGivenTwoEquations_EndsInTwoSteps(int steps, double x, double y, double residual)
    {
        // 2x + y = 1 and x + 2y = 0. The first direction is [1, 0], and half of it leaves the residual [0, -1/2]
        // the next is [0, -1/2] + 1/4 * [1, 0], and 2/3 of it leaves nothing
        var a = Matrix<double>.From([[2, 1], [1, 2]]);

        var solution = new ConjugateGradient<double>(1e-10, steps).Solve(v => a * v, [1, 0]);

        AssertClose([x, y], solution.X, 1e-15);
        Assert.Equal(residual, solution.RelativeResidual, 1e-15);
        Assert.Equal((steps, steps == 2), (solution.Iterations, solution.Converged));
    }

    [Fact]
    public void Solve_WhenGivenAnyListOfNumbers_GivesTheSameAnswer()
    {
        // 2 * 1 + 3 = 5 and 1 + 3 * 3 = 10
        var a = Matrix<double>.From([[2, 1], [1, 3]]);
        double[] array = [5, 10];

        AssertClose([1, 3], Solver.Solve(x => a * x, array).X, 1e-14);
        AssertClose([1, 3], Solver.Solve(x => a * x, [5, 10]).X, 1e-14);
        AssertClose([1, 3], Solver.Solve(x => a * x, Vector<double>.From(array)).X, 1e-14);
    }

    [Fact]
    public void Solve_WhenGivenAHotPlate_FindsTheTemperatures()
    {
        // 3 by 3 points where 4 * t - (its neighbours) = 1, and the edge around them is kept at 0. By symmetry there
        // are only the corners c, the sides s and the middle m: 4c - 2s = 1, 4s - 2c - m = 1 and 4m - 4s = 1
        // so m = s + 1/4 and c = (1 + 2s) / 4, and then 4s - (1 + 2s) / 2 - s - 1/4 = 1 gives s = 7/8
        var plate = Plate(3);

        var solution = Solver.Solve(x => plate * x, Ones(9));

        double c = 11 / 16.0, s = 7 / 8.0, m = 9 / 8.0;
        AssertClose([c, s, c, s, m, s, c, s, c], solution.X, 1e-14);
        Assert.Equal(3, solution.Iterations); // three different values, so three directions are enough
    }

    [Fact]
    public void Solve_WhenThePlateIsLarger_AgreesWithADirectSolver()
    {
        // from scipy.sparse.linalg.spsolve
        var plate = Plate(30);

        var solution = Solver.Solve(x => plate * x, Ones(900));

        Assert.True(solution.Converged);
        Assert.Equal(2.00389192972875, solution.X[0], 1e-8);
        Assert.Equal(70.6153426909967, solution.X[15 * 30 + 15], 1e-7);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(5)]
    [InlineData(12)]
    public void Solve_WhenHeatIsRandom_AgreesWithCholesky(int side)
    {
        var random = new Random(side);
        var plate = Plate(side);
        var heat = Vector<double>.Create(side * side, _ => random.NextDouble() - 0.5);

        var solution = Solver.Solve(x => plate * x, heat);

        Assert.True(solution.Converged);
        AssertClose(Cholesky<double>.Factorize(plate.ToMatrix()).Solve(heat).AsSpan(), solution.X, 1e-9);
    }

    [Fact]
    public void Solve_WhenMatrixIsNearlySingular_HasASmallResidualAndALargerError()
    {
        // the 8 by 8 Hilbert matrix has a condition number of 1.5e10. The exact x is all 1s
        var hilbert = Matrix<double>.Create(8, 8, (i, j) => 1.0 / (i + j + 1));
        var b = hilbert * Ones(8);

        var solution = new ConjugateGradient<double>(1e-8, 100).Solve(x => hilbert * x, b);

        Assert.True(solution.Converged);
        Assert.InRange((b - hilbert * solution.X).Norm / b.Norm, 0, 1e-8);
        Assert.InRange((solution.X - Ones(8)).Norm / Ones(8).Norm, 1e-4, 1e-2);
    }

    [Fact]
    public void Solve_WhenRoundingStopsItFirst_MeasuresTheResidualFromX()
    {
        // A = H * D * H, where D is diagonal from 1 down to 1e-8, and H is a reflection, so its own inverse
        // the r of the loop falls below 1e-12, but b - A * x cannot follow
        var scales = Vector<double>.Create(60, i => Math.Pow(10, -8 * i / 59.0));
        Vector<double> Reflect(Vector<double> x) => x - x.Dot(Ones(60)) / 30 * Ones(60);
        Vector<double> Multiply(Vector<double> x) => Reflect(scales.PointwiseMultiply(Reflect(x)));
        var b = Vector<double>.Create(60, i => Math.Sin(i));

        var solution = new ConjugateGradient<double>(1e-12, 20_000).Solve(Multiply, b);

        Assert.InRange(solution.Iterations, 1, 19_999);
        Assert.False(solution.Converged);
        // about 2e-9 is left, and rounding changes its first digit
        Assert.Equal((b - Multiply(solution.X)).Norm / b.Norm, solution.RelativeResidual, 1e-9);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void Solve_WhenBIsZero_ReturnsZeros(int size)
    {
        var solution = Solver.Solve(x => 2.0 * x, new Vector<double>(size));

        Assert.Equal(new double[size], solution.X.ToArray());
        Assert.Equal((0, true), (solution.RelativeResidual, solution.Converged));
    }

    [Theory]
    [InlineData(1, 0, -1, 0)] // [1, 1] . (A * [1, 1]) = 1 - 1
    [InlineData(1, 2, 1, -12)] // A has the eigenvalue -1. The second direction is [4, -2]
    [InlineData(1, double.NaN, 1, double.NaN)]
    public void Solve_WhenMatrixIsNotPositiveDefinite_Throws(double first, double both, double last, double curvature)
    {
        var a = Matrix<double>.From([[first, both], [both, last]]);
        Vector<double> b = both == 2 ? [1, 0] : [1, 1];

        var error = Assert.Throws<CalculationException>(() => Solver.Solve(x => a * x, b));

        if (both != 0) Assert.Contains($"d . (A * d) is {curvature} for", error.Message);
        Assert.Contains("positive definite", error.Message);
    }

    [Fact]
    public void Solve_WhenPreconditionerIsNotPositiveDefinite_BlamesItAndNotTheMatrix()
    {
        // r = [1, 1] / root(2) and z = [1, -1] / root(2), so r . z = 0
        var error = Assert.Throws<CalculationException>(() => Solver.Solve(x => x, [1, 1], r => [r[0], -r[1]]));

        Assert.StartsWith("The preconditioner is not positive definite: r . z is 0 in step 1", error.Message);
    }

    [Fact]
    public void Solve_WhenTheAnswerIsTooLargeToStore_DoesNotSayConverged()
    {
        // x is 1e40, and the largest float is 3.4e38
        var solution = new ConjugateGradient<float>(1e-6f, 10).Solve(x => 1e-20f * x, [1e20f]);

        Assert.False(solution.Converged);
    }

    [Fact]
    public void Solve_WhenMatrixIsNotSymmetric_NeverSaysConvergedForAWrongAnswer()
    {
        // 2x + y = 1 and 2y = 1, so x = 1/4 and y = 1/2
        var a = Matrix<double>.From([[2, 1], [0, 2]]);

        var solution = Solver.Solve(x => a * x, [1, 1]);

        Assert.False(solution.Converged);
        Assert.Equal(1000, solution.Iterations);
    }

    [Fact]
    public void Solve_WhenMultipliedByTheTranspose_SolvesAMatrixThatIsNotSymmetric()
    {
        // the same equations: A^T * A = [4, 2; 2, 5] is symmetric, and A^T * b = [2, 3]
        var a = SparseMatrix<double>.Create(2, 2, [(0, 0, 2), (0, 1, 1), (1, 1, 2)]);
        var t = a.Transpose();

        var solution = Solver.Solve(x => t * (a * x), t * [1, 1]);

        Assert.True(solution.Converged);
        AssertClose([0.25, 0.5], solution.X, 1e-15);
    }

    [Fact]
    public void Solve_WhenDividingByTheDiagonal_NeedsFarFewerSteps()
    {
        // the plate, with each point measured in its own unit, so the diagonal goes from 4 to 4e6
        var units = Vector<double>.Create(100, i => Math.Pow(10, i % 4));
        var a = SparseMatrix<double>.Create(
            100, 100, Plate(10).Entries.Select(e => (e.Row, e.Column, units[e.Row] * e.Value * units[e.Column])));
        var diagonal = a.Diagonal();

        var plain = Solver.Solve(x => a * x, units);
        var better = Solver.Solve(x => a * x, units, r => Vector<double>.Create(100, i => r[i] / diagonal[i]));

        Assert.True(plain.Converged && better.Converged);
        Assert.True(5 * better.Iterations < plain.Iterations);
        AssertClose(Lu<double>.Factorize(a.ToMatrix()).Solve(units).AsSpan(), better.X, 1e-7);
    }

    [Fact]
    public void Solve_WhenTheFunctionsReuseTheirVectors_GivesTheSameAnswer()
    {
        var plate = Plate(5);
        Vector<double> heat = Vector<double>.Create(25, i => i % 3), product = new(25), rough = new(25);

        Vector<double> Reuse(Vector<double> buffer, Vector<double> values, Vector<double> given)
        {
            values.AsSpan().CopyTo(buffer.AsWritableSpan());
            given.AsWritableSpan().Fill(100);
            return buffer;
        }

        var expected = Solver.Solve(x => plate * x, heat, r => r / 4);
        var actual = Solver.Solve(x => Reuse(product, plate * x, x), heat, r => Reuse(rough, r / 4, r));

        Assert.Equal(expected.X.ToArray(), actual.X.ToArray());
    }

    [Theory]
    [InlineData(1e-300)]
    [InlineData(1e300)]
    public void Solve_WhenBIsVerySmallOrLarge_ScalesTheAnswer(double unit)
    {
        var a = Matrix<double>.From([[2, 1], [1, 2]]);

        var solution = Solver.Solve(x => a * x, [unit, 0]);

        Assert.True(solution.Converged);
        AssertClose([2 / 3.0, -1 / 3.0], solution.X / unit, 1e-15);
    }

    [Fact]
    public void Solve_WhenGivenSinglePrecision_FindsTheAnswer()
    {
        var a = Matrix<float>.From([[2, 1], [1, 2]]);

        var solution = new ConjugateGradient<float>(1e-6f, 10).Solve(x => a * x, [3, 0]);

        Assert.True(solution.Converged);
        Assert.Equal(2, solution.X[0], 1e-6f);
        Assert.Equal(-1, solution.X[1], 1e-6f);
    }

    [Fact]
    public void Solve_WhenToleranceIsBelowRounding_StopsWithoutAnError()
    {
        // three different values need three steps. After more, r . r would round to 0, and the step would be 0 / 0
        Vector<float> diagonal = [1, 2, 3];

        var solution = new ConjugateGradient<float>(1e-30f, 100).Solve(diagonal.PointwiseMultiply, [1, 1, 1]);

        Assert.InRange(solution.Iterations, 3, 4);
        Assert.Equal(solution.RelativeResidual <= 1e-30f, solution.Converged);
        Assert.Equal(1 / 3f, solution.X[2], 1e-6f);
    }

    [Fact]
    public void Solve_WhenGivenBadArguments_NamesThem()
    {
        Assert.Throws<ArgumentNullException>("multiply", () => Solver.Solve(null!, [1]));
        Assert.Throws<ArgumentException>("multiply", () => Solver.Solve(_ => [1, 2], [1]));
        Assert.Throws<ArgumentException>("precondition", () => Solver.Solve(x => x, [1], _ => [1, 2]));

        var error = Assert.Throws<ArgumentException>("b", () => Solver.Solve(x => x, [1, double.NaN]));
        Assert.StartsWith("b[1] is NaN", error.Message);
    }

    [Fact]
    public void Constructor_WhenGivenBadSettings_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => new ConjugateGradient<double>(0, 10));
        Assert.Throws<ArgumentOutOfRangeException>("maxIterations", () => new ConjugateGradient<double>(1e-8, -1));
    }

    private static Vector<double> Ones(int length) => Vector<double>.Create(length, _ => 1);
}
