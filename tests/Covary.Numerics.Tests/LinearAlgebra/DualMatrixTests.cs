using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class DualMatrixTests
{
    // more columns than the 8 doubles a processor can add at once, and small whole numbers, so nothing rounds
    // the values and the derivatives are kept apart here, so the expected answers use only matrices of doubles
    private static readonly Matrix<double> A = Matrix<double>.Create(3, 11, (i, j) => (5 * i + 3 * j) % 7 - 3);
    private static readonly Matrix<double> ADerivative =
        Matrix<double>.Create(3, 11, (i, j) => (2 * i + 5 * j) % 9 - 4);
    private static readonly Matrix<double> B = Matrix<double>.Create(3, 11, (i, j) => (4 * i + j) % 5 - 2);
    private static readonly Matrix<double> BDerivative =
        Matrix<double>.Create(3, 11, (i, j) => (i + 4 * j) % 7 - 3);

    private static readonly Dual Scalar = new(2, 3); // the 2 and 3 below

    [Fact]
    public void MatrixOperators_WhenEntriesAreDuals_FollowTheRulesForDerivatives()
    {
        var a = Duals(A, ADerivative);
        var b = Duals(B, BDerivative);

        AssertDuals(A + B, ADerivative + BDerivative, a + b);
        AssertDuals(A - B, ADerivative - BDerivative, a - b);
        AssertDuals(-A, -ADerivative, -a);
        AssertDuals(A * 2, ADerivative * 2 + A * 3, a * Scalar);

        // q = a / s has derivative (a' - q * s') / s
        AssertDuals(A / 2, (ADerivative - A / 2 * 3) / 2, a / Scalar);

        AssertDuals(
            A.PointwiseMultiply(B),
            ADerivative.PointwiseMultiply(B) + A.PointwiseMultiply(BDerivative),
            a.PointwiseMultiply(b));
    }

    [Fact]
    public void MatrixProduct_WhenEntriesAreDuals_FollowsTheProductRule()
    {
        // (A * B)' = A' * B + A * B', where the order matters
        var bTransposed = B.Transpose();

        AssertDuals(
            A * bTransposed,
            ADerivative * bTransposed + A * BDerivative.Transpose(),
            Duals(A, ADerivative) * Duals(B, BDerivative).Transpose());
    }

    [Fact]
    public void VectorOperators_WhenEntriesAreDuals_FollowTheRulesForDerivatives()
    {
        // each vector is a matrix with one row, which was checked above
        var a = Vector<Dual>.From(Duals(A, ADerivative).Row(0));
        var b = Vector<Dual>.From(Duals(B, BDerivative).Row(1));
        var rowA = Matrix<Dual>.From([a.AsSpan().ToArray()]);
        var rowB = Matrix<Dual>.From([b.AsSpan().ToArray()]);

        AssertSame((rowA + rowB).Row(0), a + b);
        AssertSame((rowA - rowB).Row(0), a - b);
        AssertSame((-rowA).Row(0), -a);
        AssertSame((rowA * Scalar).Row(0), a * Scalar);
        AssertSame((rowA / Scalar).Row(0), a / Scalar);
        AssertSame(rowA.PointwiseMultiply(rowB).Row(0), a.PointwiseMultiply(b));

        AssertSame((rowA * rowB.Transpose()).Row(0), Vector<Dual>.From([a.Dot(b)]));
        AssertSame((rowA * rowB.Transpose()).Row(0), rowA * b);
        AssertSame((rowA.Transpose() * rowB).Row(2), Vector<Dual>.From(a.OuterProduct(b).Row(2)));
    }

    private static Matrix<Dual> Duals(Matrix<double> values, Matrix<double> derivatives) =>
        Matrix<Dual>.Create(values.Rows, values.Columns, (i, j) => new Dual(values[i, j], derivatives[i, j]));

    private static void AssertDuals(Matrix<double> values, Matrix<double> derivatives, Matrix<Dual> actual)
    {
        AssertClose(values, Matrix<double>.Create(actual.Rows, actual.Columns, (i, j) => actual[i, j].Value), 0);
        AssertClose(
            derivatives,
            Matrix<double>.Create(actual.Rows, actual.Columns, (i, j) => actual[i, j].Derivative),
            0);
    }

    private static void AssertSame(ReadOnlySpan<Dual> expected, Vector<Dual> actual)
    {
        // duals are equal when their values are, so compare the derivatives as well
        Assert.Equal(
            expected.ToArray().Select(x => (x.Value, x.Derivative)),
            actual.AsSpan().ToArray().Select(x => (x.Value, x.Derivative)));
    }
}
