using System.Numerics.Tensors;
using Covary.Numerics.LinearAlgebra;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class DoubleFactorizationTests : FactorizationTests<double>
{
    [Fact]
    public void Lu_WhenMatrixIsHardAndComplex_SolvesEveryEquation() =>
        AssertSolves(HardMatrices.All<double>(), (a, b) =>
        {
            // multiplying equation i and unknown j by complex numbers of length 1 makes the matrix no easier or harder
            var turns = Vector<Complex>.Create(a.Rows, i => Complex.FromPolarCoordinates(1, i + 1));
            var turned = Matrix<Complex>.Create(a.Rows, a.Rows, (i, j) => turns[i] * a[i, j] * turns[j]);

            var x = Lu<Complex>.Factorize(turned).Solve(Vector<Complex>.Create(b.Length, i => turns[i] * b[i]));

            return Vector<double>.Create(x.Length, j => (turns[j] * x[j]).Real);
        });

    // here, because Eigen and HermitianEigen only work with double
    [Fact]
    public void Eigen_WhenMatrixIsHard_FindsWhatItOnlyStretches() => Assert.All(HardMatrices.All<double>(), hard =>
    {
        var a = hard.A;

        var eigen = Eigen.Factorize(a);

        // A * V = V * D, where D has the values on its diagonal
        var images = Matrix<Complex>.Create(a.Rows, a.Columns, (i, j) => a[i, j]) * eigen.Vectors;
        AssertOnlyRounding(a, Matrix<double>.Create(
            a.Rows, a.Columns, (i, k) => (images[i, k] - eigen.Values[k] * eigen.Vectors[i, k]).Magnitude));

        // finding one vector twice would pass that, but the values also have to add up to the trace
        var sum = eigen.Values.AsSpan().ToArray().Aggregate((total, value) => total + value);
        AssertOnlyRounding(a, Matrix<double>.From([[(sum - a.Trace()).Magnitude]]));
    });

    [Fact]
    public void HermitianEigen_WhenMatrixIsHard_RebuildsIt() => Assert.All(HardMatrices.All<double>(), hard =>
    {
        // (A + A^T) + i * (A - A^T) is Hermitian for any A
        var n = hard.A.Rows;
        var a = Matrix<Complex>.Create(n, n, (i, j) =>
            new Complex(hard.A[i, j] + hard.A[j, i], hard.A[i, j] - hard.A[j, i]));

        var eigen = HermitianEigen.Factorize(a);

        // V * D * V^H = A, and V^H * V = I
        var v = eigen.Vectors;
        var conjugate = Matrix<Complex>.Create(n, n, (i, j) => Complex.Conjugate(v[j, i]));
        var scaled = Matrix<Complex>.Create(n, n, (i, k) => v[i, k] * eigen.Values[k]);
        AssertOnlyRounding(Sizes(a), Sizes(scaled * conjugate - a));
        AssertOnlyRounding(Matrix<double>.Identity(n), Sizes(conjugate * v - Matrix<Complex>.Identity(n)));

        static Matrix<double> Sizes(Matrix<Complex> matrix) =>
            Matrix<double>.Create(matrix.Rows, matrix.Columns, (i, j) => matrix[i, j].Magnitude);
    });
}

public class FloatFactorizationTests : FactorizationTests<float>;

/// <summary>
/// What every factorisation promises for all of the HardMatrices: the answer is right to within rounding, or there is a
/// CalculationException, and never a wrong number in silence.
/// </summary>
public abstract class FactorizationTests<T>
    where T : System.Numerics.IFloatingPointIeee754<T>, System.Numerics.IMinMaxValue<T>
{
    [Fact]
    public void Lu_WhenMatrixIsHard_SolvesEveryEquation() =>
        AssertSolves(HardMatrices.All<T>(), (a, b) => Lu<T>.Factorize(a).Solve(b));

    [Fact]
    public void BandedLu_WhenMatrixIsHard_SolvesEveryEquation() => AssertSolves(HardMatrices.All<T>(), (a, b) =>
    {
        // a band so wide that it holds every entry
        var width = a.Rows - 1;
        return BandedLu<T>.Factorize(BandedMatrix<T>.Create(a.Rows, width, width, (i, j) => a[i, j])).Solve(b);
    });

    [Fact]
    public void Cholesky_WhenMatrixIsHard_SolvesEveryEquation() =>
        AssertSolves(HardMatrices.Covariances<T>(), (a, b) => Cholesky<T>.Factorize(a).Solve(b));

    [Fact]
    public void SparseLu_WhenMatrixIsHard_SolvesEveryEquation() =>
        AssertSolves(HardMatrices.All<T>(), (a, b) => SparseLu<T>.Factorize(WithEveryEntry(a)).Solve(b));

    [Fact]
    public void SparseCholesky_WhenMatrixIsHard_SolvesEveryEquation() =>
        AssertSolves(HardMatrices.Covariances<T>(), (a, b) => SparseCholesky<T>.Factorize(WithEveryEntry(a)).Solve(b));

    [Fact]
    public void Qr_WhenMatrixIsHard_SolvesTheEquationsTogether()
    {
        // least squares adds up the squares of the gaps in all the equations, so the largest one decides what is small
        AssertSolves(HardMatrices.All<T>(), (a, b) => Qr<T>.Factorize(a).SolveClosest(b), together: true);
    }

    [Fact]
    public void Lu_WhenGivenAMatrix_AnswersEachColumnAsItWouldAlone() => Assert.All(HardMatrices.All<T>(), hard =>
    {
        var lu = Lu<T>.Factorize(hard.A);

        AssertSolvesEachColumn(hard.A, b => lu.Solve(b), lu.Solve);
    });

    [Fact]
    public void Cholesky_WhenAVariableIsMadeFromTheOthers_RefusesTheMatrix() =>
        Assert.All(HardMatrices.Singular<T>(), hard =>
        {
            Assert.Throws<CalculationException>(() => Cholesky<T>.Factorize(hard.A));
            Assert.False(Cholesky<T>.TryFactorize(hard.A, out _));
        });

    [Fact]
    public void Cholesky_WhenGivenAMatrix_AnswersEachColumnAsItWouldAlone() =>
        Assert.All(HardMatrices.Covariances<T>(), hard =>
        {
            if (!Cholesky<T>.TryFactorize(hard.A, out var cholesky))
            {
                Assert.True(hard.NearlySingular);
                return;
            }

            AssertSolvesEachColumn(hard.A, b => cholesky.Solve(b), cholesky.Solve);
        });

    [Fact]
    public void Qr_WhenGivenAMatrix_AnswersEachColumnAsItWouldAlone() =>
        Assert.All(HardMatrices.All<T>().Where(hard => !hard.NearlySingular), hard =>
        {
            var qr = Qr<T>.Factorize(hard.A);

            AssertSolvesEachColumn(hard.A, b => qr.SolveClosest(b), qr.SolveClosest);
        });

    [Fact]
    public void Svd_WhenMatrixIsHard_RebuildsIt() => Assert.All(HardMatrices.All<T>(), hard =>
    {
        var svd = Svd<T>.Factorize(hard.A);

        AssertRebuilds(hard.A, ScaleColumns(svd.LeftVectors, svd.Values) * svd.RightVectors.Transpose());
        AssertOrthonormal(svd.LeftVectors);
        AssertOrthonormal(svd.RightVectors);
    });

    [Fact]
    public void MatrixOperations_WhenMatrixIsHard_LoseOnlyTheDigitsOfTheCondition() =>
        Assert.All(HardMatrices.All<T>(), hard =>
        {
            var a = hard.A;
            var svd = Svd<T>.Factorize(a);
            if (svd.Rank == 0) return;

            // A * P * A = A, where P is the pseudo-inverse. P has entries as large as 1 / the smallest value above 0
            // so its rounding error grows by the condition number, without the values that count as 0
            var condition = svd.Values[0] / svd.Values[svd.Rank - 1];
            AssertOnlyRounding(a, (a * a.PseudoInverse() * a - a) / condition);
        });

    [Fact]
    public void SymmetricEigen_WhenMatrixIsHard_RebuildsIt() => Assert.All(HardMatrices.All<T>(), hard =>
    {
        // A + A^T is symmetric for any A, and has negative eigenvalues too, unless A is a covariance
        var a = hard.A + hard.A.Transpose();

        var eigen = SymmetricEigen<T>.Factorize(a);

        AssertRebuilds(a, ScaleColumns(eigen.Vectors, eigen.Values) * eigen.Vectors.Transpose());
        AssertOrthonormal(eigen.Vectors);
    });

    [Fact]
    public void GeneralizedSymmetricEigen_WhenMatricesAreHard_GivesVectorsThatFitBoth() =>
        Assert.All(HardMatrices.Covariances<T>(), hard =>
        {
            var n = hard.A.Rows;
            var a = Matrix<T>.CreateSymmetric(n, (i, j) => T.Sin(T.CreateChecked(i * j + 1)));

            GeneralizedSymmetricEigen<T> eigen;
            try
            {
                eigen = GeneralizedSymmetricEigen<T>.Factorize(a, hard.A);
            }
            catch (CalculationException) when (hard.NearlySingular)
            {
                return;
            }

            // each term of x_k^T * B * x_l can be far above the 1 or 0 that is left, so compare with those terms
            var x = eigen.Vectors;
            var values = Matrix<T>.Create(n, n, (i, j) => i == j ? eigen.Values[i] : T.Zero);
            AssertFits(hard.A, x, Matrix<T>.Identity(n));
            AssertFits(a, x, values);
        });

    [Fact]
    public void PivotedCholesky_WhenMatrixIsHard_RebuildsIt() => Assert.All(HardMatrices.Covariances<T>(), hard =>
    {
        // it allows itself an error of 10 times the tolerance, which this makes equal to the limit
        var tolerance = Limit(hard.A.Rows) * LargestEntry(hard.A) / T.CreateChecked(10);

        var factor = PivotedCholesky<T>.Factorize(hard.A, tolerance);

        // R * e_k is column k of R, where e_k is column k of the identity
        var axes = Matrix<T>.Identity(factor.Rank);
        var columns = Enumerable.Range(0, factor.Rank).Select(k => factor.Multiply(axes.Column(k))).ToArray();
        var root = Matrix<T>.Create(hard.A.Rows, factor.Rank, (i, k) => columns[k][i]);
        AssertRebuilds(hard.A, root * root.Transpose());
    });

    private static SparseMatrix<T> WithEveryEntry(Matrix<T> a) => SparseMatrix<T>.Create(
        a.Rows,
        a.Rows,
        from i in Enumerable.Range(0, a.Rows)
        from j in Enumerable.Range(0, a.Rows)
        select (i, j, a[i, j]));

    /// <summary>The rounding error to allow, as a share of the numbers that went in.</summary>
    private static T Limit(int n)
    {
        // each entry is changed about n times, and each time rounds it by up to about epsilon
        // allow 20 times that, because there are several rounds: elimination and substitution, or sweeps of rotations,
        // and Svd sets values under 10 * n * epsilon to 0
        var epsilon = T.BitIncrement(T.One) - T.One;

        return T.CreateChecked(20 * n) * epsilon;
    }

    /// <summary>
    /// Checks A * x = b. The answer x itself can be far from exact when A is nearly singular, but putting it back into
    /// the equations still leaves only rounding.
    /// </summary>
    private protected static void AssertSolves(
        IEnumerable<HardMatrix<T>> matrices, Func<Matrix<T>, Vector<T>, Vector<T>> solve, bool together = false)
    {
        Assert.All(matrices, hard =>
        {
            var a = hard.A;

            var exact = Vector<T>.Create(a.Columns, i => T.Sin(T.CreateChecked(i + 1)));
            var b = a * exact;

            Vector<T> x;
            try
            {
                x = solve(a, b);
            }
            catch (CalculationException) when (hard.NearlySingular)
            {
                return;
            }

            // compare the gap in each equation with the size of the terms that should cancel in it
            // measure against the x that b was made from, so that an enormous wrong x cannot excuse its own error
            var gaps = Magnitudes(a * x - b);
            var terms = Magnitudes(a) * Magnitudes(exact) + Magnitudes(b);
            for (var i = 0; i < a.Rows; i++)
            {
                var allowed = Limit(a.Rows) * (together ? Largest(terms.AsSpan()) : terms[i]);
                Assert.True(gaps[i] <= allowed, $"Equation {i} is wrong by {gaps[i]}, and rounding allows {allowed}");
            }
        });
    }

    /// <summary>Checks for equal digits, or that the matrix has no answer if one of its columns has none.</summary>
    private static void AssertSolvesEachColumn(
        Matrix<T> a, Func<Vector<T>, Vector<T>> solve, Func<Matrix<T>, Matrix<T>> solveAll)
    {
        // answers of very different sizes, and one that is 0
        T[] sizes = [T.One, T.CreateChecked(1e-6), T.Zero, T.CreateChecked(1e6)];
        var b = a * Matrix<T>.Create(a.Columns, sizes.Length, (i, j) => T.Sin(T.CreateChecked(i + j + 1)) * sizes[j]);

        Vector<T>[] expected;
        try
        {
            expected = [.. sizes.Select((_, j) => solve(b.Column(j)))];
        }
        catch (CalculationException)
        {
            Assert.Throws<CalculationException>(() => solveAll(b));
            return;
        }

        var x = solveAll(b);
        Assert.All(expected, (column, j) => Assert.Equal(column.AsSpan().ToArray(), x.Column(j).AsSpan().ToArray()));
    }

    private static void AssertRebuilds(Matrix<T> a, Matrix<T> rebuilt) => AssertOnlyRounding(a, rebuilt - a);

    /// <summary>Checks that no error is larger than rounding can make it, next to the largest entry of a.</summary>
    protected static void AssertOnlyRounding(Matrix<T> a, Matrix<T> errors)
    {
        var error = LargestEntry(errors);
        var allowed = Limit(a.Rows) * LargestEntry(a);

        Assert.True(error <= allowed, $"An entry is wrong by {error}, and rounding allows {allowed}");
    }

    /// <summary>Checks x^T * m * x, with the size of the terms that were added up in it.</summary>
    private static void AssertFits(Matrix<T> m, Matrix<T> x, Matrix<T> expected)
    {
        var errors = x.Transpose() * m * x - expected;
        var terms = Magnitudes(x).Transpose() * Magnitudes(m) * Magnitudes(x);

        Assert.True(
            LargestEntry(errors) <= Limit(m.Rows) * LargestEntry(terms),
            $"An entry is wrong by {LargestEntry(errors)}, and the largest sum of terms is {LargestEntry(terms)}");
    }

    private static void AssertOrthonormal(Matrix<T> q) =>
        AssertRebuilds(Matrix<T>.Identity(q.Columns), q.Transpose() * q);

    private static Matrix<T> ScaleColumns(Matrix<T> matrix, Vector<T> scales) =>
        Matrix<T>.Create(matrix.Rows, matrix.Columns, (i, j) => matrix[i, j] * scales[j]);

    private static Matrix<T> Magnitudes(Matrix<T> matrix) =>
        Matrix<T>.Create(matrix.Rows, matrix.Columns, (i, j) => T.Abs(matrix[i, j]));

    private static Vector<T> Magnitudes(Vector<T> vector) =>
        Vector<T>.Create(vector.Length, i => T.Abs(vector[i]));

    private static T LargestEntry(Matrix<T> matrix) =>
        Enumerable.Range(0, matrix.Rows).Select(i => Largest(matrix.Row(i))).Aggregate(T.Zero, T.Max);

    private static T Largest(ReadOnlySpan<T> values) => T.Abs(TensorPrimitives.MaxMagnitude(values));
}
