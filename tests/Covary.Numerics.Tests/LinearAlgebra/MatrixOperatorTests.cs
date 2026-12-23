using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class MatrixOperatorTests
{
    [Fact]
    public void Multiply_WhenGivenRectangularMatrixAndVector_ReturnsOneValuePerRow()
    {
        var m = Matrix<int>.Create(2, 3, (i, j) => 3 * i + j + 1);
        var v = Vector<int>.From([2, -1, 3]);

        Assert.Equal([9, 21], (m * v).AsSpan().ToArray());
    }

    [Fact]
    public void Multiply_WhenGivenRectangularMatrices_ReturnsRowsTimesColumns()
    {
        var a = Matrix<int>.From([[1, 2, 3], [4, 5, 6]]);
        var b = Matrix<int>.From([[1, 0], [0, 1], [1, 1]]);

        AssertRows(a * b, [4, 5], [10, 11]);
        AssertRows(b * a, [1, 2, 3], [4, 5, 6], [5, 7, 9]);
    }

    [Fact]
    public void Multiply_WhenOrderIsSwapped_ReturnsADifferentMatrix()
    {
        var a = Matrix<int>.From([[1, 2], [3, 4]]);
        var swap = Matrix<int>.From([[0, 1], [1, 0]]);

        // on the right it swaps the columns of a, and on the left it swaps the rows
        AssertRows(a * swap, [2, 1], [4, 3]);
        AssertRows(swap * a, [3, 4], [1, 2]);
    }

    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(1, 6, 1)]
    [InlineData(5, 1, 9)]
    [InlineData(7, 4, 3)]
    [InlineData(4, 19, 33)]
    public void Multiply_WhenComparedWithPlainTripleLoop_ReturnsSameEntries(int rows, int inner, int columns)
    {
        var random = new Random(1);
        var a = Matrix<double>.Create(rows, inner, (_, _) => random.NextDouble() - 0.5);
        var b = Matrix<double>.Create(inner, columns, (_, _) => random.NextDouble() - 0.5);

        var product = a * b;

        for (var i = 0; i < rows; i++)
        {
            for (var j = 0; j < columns; j++)
            {
                var expected = 0.0;
                for (var k = 0; k < inner; k++)
                {
                    expected += a[i, k] * b[k, j];
                }

                Assert.Equal(expected, product[i, j], precision: 12);
            }
        }
    }

    [Fact]
    public void Multiply_WhenEntriesAreComplex_DoesNotConjugateEitherFactor()
    {
        var i = Complex.ImaginaryOne;
        var a = Matrix<Complex>.Create(1, 2, (_, column) => column == 0 ? 1 + i : 2 - i);
        var b = Matrix<Complex>.Create(2, 1, (row, _) => row == 0 ? i : 1 + i);

        AssertRows(a * b, [2 + 2 * i]);
    }

    [Theory]
    [InlineData(0, 3)]
    [InlineData(2, 0)]
    [InlineData(0, 0)]
    public void Multiply_WhenAnOuterDimensionIsZero_PreservesResultShape(int rows, int columns)
    {
        var product = new Matrix<double>(rows, 2) * new Matrix<double>(2, columns);

        Assert.Equal(rows, product.Rows);
        Assert.Equal(columns, product.Columns);
    }

    [Fact]
    public void Multiply_WhenInnerDimensionIsZero_ReturnsZeroMatrix()
    {
        var product = new Matrix<double>(2, 0) * new Matrix<double>(0, 3);

        AssertRows(product, [0, 0, 0], [0, 0, 0]);
    }

    [Fact]
    public void Multiply_WhenGivenScalarOnEitherSide_ScalesEveryEntry()
    {
        var m = Matrix<int>.Create(2, 3, (i, j) => 3 * i + j + 1);

        AssertRows(m * -2, [-2, -4, -6], [-8, -10, -12]);
        AssertRows(-2 * m, [-2, -4, -6], [-8, -10, -12]);
    }

    [Fact]
    public void Divide_WhenGivenScalar_DividesEveryEntry()
    {
        var m = Matrix<double>.Create(2, 3, (i, j) => 3 * i + j + 1);

        AssertRows(m / 2, [0.5, 1, 1.5], [2, 2.5, 3]);
    }

    [Fact]
    public void Add_WhenMatricesAreTheSameSize_AddsMatchingEntries()
    {
        var a = Matrix<int>.Create(2, 3, (i, j) => 3 * i + j + 1);
        var b = Matrix<int>.Create(2, 3, (i, j) => 10 * (i + j));

        AssertRows(a + b, [1, 12, 23], [14, 25, 36]);
    }

    [Fact]
    public void Subtract_WhenMatricesAreTheSameSize_SubtractsSecondFromFirst()
    {
        var a = Matrix<int>.Create(2, 3, (i, j) => 3 * i + j + 1);
        var b = Matrix<int>.Create(2, 3, (i, j) => 10 * (i + j));

        AssertRows(a - b, [1, -8, -17], [-6, -15, -24]);
    }

    [Fact]
    public void Negate_WhenGivenMatrix_FlipsEverySign()
    {
        var m = Matrix<int>.Create(2, 2, (i, j) => i - j);

        AssertRows(-m, [0, 1], [-1, 0]);
    }

    [Fact]
    public void PointwiseMultiply_WhenMatricesAreTheSameSize_MultipliesMatchingEntries()
    {
        var a = Matrix<int>.Create(2, 3, (i, j) => 3 * i + j + 1);
        var b = Matrix<int>.Create(2, 3, (i, j) => i - j);

        AssertRows(a.PointwiseMultiply(b), [0, -2, -6], [4, 0, -6]);
    }

    [Fact]
    public void ScaleRows_WhenGivenAFactorForEachRow_MultipliesByTheDiagonalMatrix()
    {
        var a = Matrix<int>.From([[1, 2, 3], [4, 5, 6]]);

        AssertRows(a.ScaleRows([10, -1]), [10, 20, 30], [-4, -5, -6]);
        AssertRows(Matrix<int>.From([[10, 0], [0, -1]]) * a, [10, 20, 30], [-4, -5, -6]);
        AssertRows(a, [1, 2, 3], [4, 5, 6]);
    }

    [Fact]
    public void ScaleRows_WhenThereIsAFactorForEachColumn_ThrowsArgumentException()
    {
        var error = Assert.Throws<ArgumentException>("factors", () => new Matrix<double>(2, 3).ScaleRows([1, 2, 3]));

        Assert.Contains("Expected 2 factors, one for each row, but got 3", error.Message);
    }

    [Fact]
    public void Operators_WhenApplied_LeaveInputsUnchanged()
    {
        var a = Matrix<double>.Create(2, 2, (i, j) => 2 * i + j + 1);
        var b = Matrix<double>.Create(2, 2, (i, j) => 5);

        _ = a + b;
        _ = a - b;
        _ = a * b;
        _ = a * 3;
        _ = a / 3;
        _ = -a;
        _ = a.PointwiseMultiply(b);

        AssertRows(a, [1, 2], [3, 4]);
        AssertRows(b, [5, 5], [5, 5]);
    }

    [Fact]
    public void Multiply_WhenVectorLengthDiffersFromColumnCount_ThrowsArgumentException()
    {
        var m = new Matrix<double>(2, 3);
        var v = new Vector<double>(2);

        var error = Assert.Throws<ArgumentException>(() => m * v);

        Assert.Equal("Vector must have 3 values, one for each column of the matrix, but has 2", error.Message);
    }

    [Fact]
    public void Multiply_WhenInnerDimensionsDiffer_ThrowsArgumentException()
    {
        var m = new Matrix<double>(2, 3);

        var error = Assert.Throws<ArgumentException>(() => m * m);

        Assert.Equal("Second matrix must have 3 rows, one for each column of the first, but has 2", error.Message);
    }

    // 3 x 2 has the same number of entries as 2 x 3, so comparing entry counts is not enough
    [Theory]
    [InlineData(3, 2)]
    [InlineData(2, 2)]
    [InlineData(1, 3)]
    public void EntrywiseOperations_WhenSizesDiffer_ThrowArgumentException(int rows, int columns)
    {
        var a = new Matrix<double>(2, 3);
        var b = new Matrix<double>(rows, columns);

        var error = Assert.Throws<ArgumentException>(() => a + b);
        Assert.Throws<ArgumentException>(() => a - b);
        Assert.Throws<ArgumentException>(() => a.PointwiseMultiply(b));
        Assert.Equal($"Matrices must be the same size, but are 2 by 3 and {rows} by {columns}", error.Message);
    }
}
