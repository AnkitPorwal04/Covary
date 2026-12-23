using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class GmresTests
{
    private static readonly Gmres<double> Solver = new(1e-10, 2000);

    [Theory]
    [InlineData(0, 0, 0, 1)]
    [InlineData(1, 0.12, 0, 0.8)]
    [InlineData(2, 0.2, -0.4, 0)]
    public void Solve_WhenGivenTwoEquations_EndsInTwoSteps(int steps, double x, double y, double residual)
    {
        // 3x - y = 1 and 4x + 2y = 0. From x = [t, 0] the residual is [1 - 3t, -4t], which is shortest at t = 3/25,
        // where it is [16, -12] / 25. The second step removes the rest
        var a = Matrix<double>.From([[3, -1], [4, 2]]);

        var solution = new Gmres<double>(1e-10, steps).Solve(v => a * v, [1, 0]);

        AssertClose([x, y], solution.X, 1e-15);
        Assert.Equal(residual, solution.RelativeResidual, 1e-15);
        Assert.Equal((steps, steps == 2), (solution.Iterations, solution.Converged));
    }

    [Fact]
    public void Solve_WhenGivenAnyListOfNumbers_GivesTheSameAnswer()
    {
        // 3 * 1 - 2 = 1 and 4 * 1 + 2 * 2 = 8
        var a = Matrix<double>.From([[3, -1], [4, 2]]);
        double[] array = [1, 8];

        AssertClose([1, 2], Solver.Solve(x => a * x, array).X, 1e-14);
        AssertClose([1, 2], Solver.Solve(x => a * x, [1, 8]).X, 1e-14);
        AssertClose([1, 2], Solver.Solve(x => a * x, Vector<double>.From(array)).X, 1e-14);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(20)]
    public void Solve_WhenTheFirstStepsDoNotHelp_GoesOn(int size)
    {
        // A * r is perpendicular to r until the last step
        var solution = SolveRing(size);

        Assert.Equal((size, true), (solution.Iterations, solution.Converged));
        Assert.Equal(1, solution.X[size - 1]);
    }

    [Fact]
    public void Solve_WhenAWholeRoundDoesNotHelp_StopsWithoutSayingConverged()
    {
        // the first step that helps is number 40, and it cannot remember more than 30
        var solution = SolveRing(40);

        Assert.Equal((30, false), (solution.Iterations, solution.Converged));
        Assert.Equal((0, 1), (solution.X.Norm, solution.RelativeResidual));
    }

    [Fact]
    public void Solve_WhenAWindCarriesTheHeat_AgreesWithADirectSolver()
    {
        // from scipy.sparse.linalg.spsolve. Its gmres and bicgstab agree to 13 digits
        var plate = Plate(20, (_, _) => (100, 50));

        var solution = Solver.Solve(x => plate * x, Ones(400));

        Assert.True(solution.Converged);
        Assert.Equal(0.123631708290994, solution.X[0], 1e-9);
        Assert.Equal(2.23259808381722, solution.X[210], 1e-9);
        Assert.Equal(2.5030544261465, solution.X[399], 1e-9);
    }

    [Fact]
    public void Solve_WhenItNeedsSeveralRounds_KeepsWhatEarlierOnesFound()
    {
        // it takes about 500 steps in 24 rounds, and more than 2,000 if each round forgets the ones before
        // if none were ever forgotten, there would be no room for new directions after 30 rounds and 465 steps
        var random = new Random(2);
        var a = RandomMatrix(400, random, largest: 3.2);
        var b = Vector<double>.Create(400, _ => random.NextDouble());

        var solution = new Gmres<double>(1e-10, 800).Solve(x => a * x, b);

        Assert.True(solution.Converged);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(25)]
    [InlineData(200)]
    public void Solve_WhenEntriesAreRandom_AgreesWithLu(int size)
    {
        var random = new Random(size);
        var a = RandomMatrix(size, random, largest: 0.5);
        var b = Vector<double>.Create(size, _ => random.NextDouble());

        var solution = Solver.Solve(x => a * x, b);

        Assert.True(solution.Converged);
        AssertClose(Lu<double>.Factorize(a.ToMatrix()).Solve(b).AsSpan(), solution.X, 1e-9);
    }

    [Fact]
    public void Solve_WhenGivenMoreSteps_NeverLeavesALargerResidual()
    {
        var plate = Plate(8, (x, y) => (300 * (y - 0.5), 300 * (0.5 - x)));

        var residuals = Enumerable.Range(0, 60)
            .Select(steps => new Gmres<double>(1e-10, steps).Solve(x => plate * x, Ones(64)).RelativeResidual)
            .ToArray();

        Assert.All(residuals.Zip(residuals.Skip(1)), pair => Assert.True(pair.Second <= pair.First + 1e-14));
    }

    [Fact]
    public void Solve_WhenToleranceIsBelowRounding_KeepsTheAnswer()
    {
        // b - A * x cannot follow r below about 1e-14, and steps after that must not spoil x
        var plate = Plate(20, (_, _) => (100, 50));

        var solution = new Gmres<double>(1e-16, 2000).Solve(x => plate * x, Ones(400));

        Assert.False(solution.Converged);
        Assert.InRange(solution.RelativeResidual, 0, 1e-12);
    }

    [Fact]
    public void Solve_WhenARoundMakesItWorse_UndoesThatRound()
    {
        // three rounds take 30 + 29 + 28 steps. The fourth only adds rounding, about 10 times what was left
        var random = new Random(1);
        var a = RandomMatrix(200, random, largest: 2);
        var b = Vector<double>.Create(200, _ => random.NextDouble());

        var three = new Gmres<double>(1e-16, 87).Solve(x => a * x, b);
        var all = new Gmres<double>(1e-16, 2000).Solve(x => a * x, b);

        Assert.True(all.Iterations > 87);
        Assert.InRange(all.RelativeResidual, 0, three.RelativeResidual);
    }

    [Fact]
    public void Solve_WhenTheCallerKeepsAProduct_DoesNotChangeIt()
    {
        var a = Matrix<double>.From([[3, -1], [4, 2]]);
        var kept = new List<(Vector<double> Product, double[] Values)>();

        Solver.Solve(x =>
        {
            var product = a * x;
            kept.Add((product, product.ToArray()));
            return product;
        }, [1, 0]);

        Assert.All(kept, k => Assert.Equal(k.Values, k.Product.ToArray()));
    }

    [Fact]
    public void Solve_WhenThereIsNoSolution_ReturnsTheClosestAndDoesNotSayConverged()
    {
        // x + y cannot be 1 and 0. At 1/2 both are wrong by 1/2, and |[1/2, 1/2]| is root(1/2)
        var a = Matrix<double>.From([[1, 1], [1, 1]]);

        var solution = Solver.Solve(x => a * x, [1, 0]);

        Assert.False(solution.Converged);
        Assert.Equal(0.5, solution.X[0] + solution.X[1], 1e-15);
        Assert.Equal(Math.Sqrt(0.5), solution.RelativeResidual, 1e-15);
        Assert.InRange(solution.X.Norm, 0, 1);
    }

    [Fact]
    public void Solve_WhenOnlyRoundingIsLeftOfADirection_KeepsTheClosestAnswer()
    {
        // twice the second row is the first and the third, so no a * x has a part along [1, -2, 1] / root(6)
        // b has a part of 1 / root(6) along it, and that is what is left. The third direction is only rounding
        var a = Matrix<double>.From([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);

        var solution = Solver.Solve(x => a * x, [1, 0, 0]);

        Assert.False(solution.Converged);
        Assert.Equal(1 / Math.Sqrt(6), solution.RelativeResidual, 1e-12);
    }

    [Fact]
    public void Solve_WhenDividingByTheDiagonal_NeedsFewerSteps()
    {
        // each equation in its own unit, from 1 to 1000
        var units = Vector<double>.Create(100, i => Math.Pow(10, i % 4));
        var plate = Plate(10, (_, _) => (30, 10));
        var a = SparseMatrix<double>.Create(
            100, 100, plate.Entries.Select(e => (e.Row, e.Column, units[e.Row] * e.Value)));
        var diagonal = a.Diagonal();

        var plain = Solver.Solve(x => a * x, units);
        var better = Solver.Solve(x => a * x, units, r => Vector<double>.Create(100, i => r[i] / diagonal[i]));

        Assert.True(better.Converged);
        Assert.True(2 * better.Iterations < plain.Iterations);
        AssertClose(Lu<double>.Factorize(plate.ToMatrix()).Solve(Ones(100)).AsSpan(), better.X, 1e-8);
    }

    [Fact]
    public void Solve_WhenTheFunctionsReuseTheirVectors_GivesTheSameAnswer()
    {
        var plate = Plate(5, (_, _) => (10, 20));
        Vector<double> heat = Vector<double>.Create(25, i => i % 3), buffer = new(25);

        // both functions write to the same vector, and spoil the one that they are given
        Vector<double> Reuse(Vector<double> values, Vector<double> given)
        {
            values.AsSpan().CopyTo(buffer.AsWritableSpan());
            given.AsWritableSpan().Fill(100);
            return buffer;
        }

        var expected = Solver.Solve(x => plate * x, heat, r => r / 4);
        var actual = Solver.Solve(x => Reuse(plate * x, x), heat, r => Reuse(r / 4, r));

        Assert.Equal(expected.X.ToArray(), actual.X.ToArray());
    }

    [Theory]
    [InlineData(1e-300, 1)]
    [InlineData(1e300, 1)]
    [InlineData(1, 1e-300)]
    [InlineData(1, 1e300)]
    public void Solve_WhenUnitsAreVerySmallOrLarge_ScalesTheAnswer(double unitOfA, double unitOfB)
    {
        var a = unitOfA * Matrix<double>.From([[3, -1], [4, 2]]);

        var solution = Solver.Solve(x => a * x, [unitOfB, 0]);

        Assert.True(solution.Converged);
        AssertClose([0.2, -0.4], solution.X * unitOfA / unitOfB, 1e-14);
    }

    [Fact]
    public void Solve_WhenGivenSinglePrecision_FindsTheAnswer()
    {
        var a = Matrix<float>.From([[3, -1], [4, 2]]);

        var solution = new Gmres<float>(1e-6f, 10).Solve(x => a * x, [1, 0]);

        Assert.True(solution.Converged);
        Assert.Equal(0.2f, solution.X[0], 1e-6f);
        Assert.Equal(-0.4f, solution.X[1], 1e-6f);
    }

    [Fact]
    public void Solve_WhenTheAnswerCannotBeStoredOrIsNaN_DoesNotSayConverged()
    {
        // 1e40 is above the largest float
        Assert.False(new Gmres<float>(1e-6f, 10).Solve(x => 1e-20f * x, [1e20f]).Converged);
        Assert.False(Solver.Solve(x => double.NaN * x, [1]).Converged);
    }

    [Fact]
    public void Solve_WhenBIsZero_ReturnsZeros()
    {
        var solution = Solver.Solve(x => 2.0 * x, new Vector<double>(3));

        Assert.Equal([0, 0, 0], solution.X.ToArray());
        Assert.Equal((0, 0, true), (solution.Iterations, solution.RelativeResidual, solution.Converged));
    }

    [Fact]
    public void Solve_WhenGivenBadArguments_NamesThem()
    {
        Assert.Throws<ArgumentNullException>("multiply", () => Solver.Solve(null!, [1]));
        Assert.Throws<ArgumentException>("multiply", () => Solver.Solve(_ => [1, 2], [1]));
        Assert.Throws<ArgumentException>("precondition", () => Solver.Solve(x => x, [1], _ => [1, 2]));
        Assert.Throws<ArgumentException>("b", () => Solver.Solve(x => x, [1, double.NaN]));
    }

    [Fact]
    public void Constructor_WhenGivenBadSettings_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => new Gmres<double>(0, 10));
        Assert.Throws<ArgumentOutOfRangeException>("maxIterations", () => new Gmres<double>(1e-8, -1));
    }

    /// <summary>Each value of x moves on by one place, and the last to the first. b is [1, 0, 0, ...].</summary>
    private static LinearSolution<double> SolveRing(int size)
    {
        var ring = SparseMatrix<double>.Create(
            size, size, Enumerable.Range(0, size).Select(i => ((i + 1) % size, i, 1.0)));

        return Solver.Solve(x => ring * x, Vector<double>.Create(size, i => i == 0 ? 1 : 0));
    }

    /// <summary>4 on the diagonal, and about 5 other entries in each row, from -largest to largest.</summary>
    private static SparseMatrix<double> RandomMatrix(int size, Random random, double largest)
    {
        var diagonal = Enumerable.Range(0, size).Select(i => (i, i, 4.0));
        var others = Enumerable.Range(0, 5 * size)
            .Select(_ => (random.Next(size), random.Next(size), 2 * largest * random.NextDouble() - largest));

        return SparseMatrix<double>.Create(size, size, diagonal.Concat(others));
    }

    private static Vector<double> Ones(int length) => Vector<double>.Create(length, _ => 1);

    /// <summary>
    /// A hot plate of side * side points, from 0 to 1 both ways, under a wind that carries heat along. Each point is
    /// 4 * t - (its neighbours), and also takes heat from the neighbour that the wind comes from.
    /// </summary>
    private static SparseMatrix<double> Plate(int side, Func<double, double, (double Along, double Across)> wind)
    {
        var gap = 1.0 / (side + 1);
        var entries = new List<(int, int, double)>();
        for (var i = 0; i < side * side; i++)
        {
            var (row, column) = (i / side, i % side);
            var (along, across) = wind((row + 1) * gap, (column + 1) * gap);

            void Neighbor(bool isInside, int j, double speed)
            {
                var weight = 1 + Math.Max(speed * gap, 0);
                entries.Add((i, i, weight));
                if (isInside) entries.Add((i, j, -weight));
            }

            Neighbor(row > 0, i - side, along);
            Neighbor(row < side - 1, i + side, -along);
            Neighbor(column > 0, i - 1, across);
            Neighbor(column < side - 1, i + 1, -across);
        }

        return SparseMatrix<double>.Create(side * side, side * side, entries);
    }
}
