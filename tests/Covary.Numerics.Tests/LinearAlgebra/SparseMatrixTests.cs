using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class SparseMatrixTests
{
    // [ 5 0 0 ]
    // [ 0 0 0 ]
    // [ 1 0 2 ]
    // [ 0 3 0 ]
    private static readonly SparseMatrix<int> Example =
        SparseMatrix<int>.Create(4, 3, [(3, 1, 3), (2, 2, 2), (0, 0, 5), (2, 0, 1)]);

    [Fact]
    public void Create_WhenEntriesAreInAnyOrder_StoresThemRowByRow()
    {
        Assert.Equal([(0, 0, 5), (2, 0, 1), (2, 2, 2), (3, 1, 3)], Example.Entries);
        AssertRows(Example.ToMatrix(), [5, 0, 0], [0, 0, 0], [1, 0, 2], [0, 3, 0]);
        Assert.Equal((2, 0), (Example[2, 2], Example[2, 1]));
    }

    [Fact]
    public void Create_WhenEntriesRepeat_AddsThemUp()
    {
        // so the entries of two matrices give their sum
        var more = SparseMatrix<int>.Create(4, 3, [(2, 2, 10), (1, 1, 4), (2, 2, 20)]);

        var sum = SparseMatrix<int>.Create(4, 3, Example.Entries.Concat(more.Entries));

        AssertRows(sum.ToMatrix(), [5, 0, 0], [0, 4, 0], [1, 0, 32], [0, 3, 0]);
        Assert.Equal(5, sum.Entries.Count());
    }

    [Fact]
    public void ToString_WhenGivenWorkedExample_SaysHowMuchIsStored()
    {
        Assert.Equal("(4 by 3, with 4 entries stored)", Example.ToString());
    }

    [Fact]
    public void Multiply_WhenGivenWorkedExample_AddsUpEachRow()
    {
        // row 2 is 1 * 1 + 2 * 100, and row 1 has nothing to add
        Assert.Equal([5, 0, 201, 30], (Example * [1, 10, 100]).ToArray());
    }

    [Fact]
    public void Transpose_WhenGivenWorkedExample_SwapsRowsAndColumns()
    {
        AssertRows(Example.Transpose().ToMatrix(), [5, 0, 1, 0], [0, 0, 0, 3], [0, 0, 2, 0]);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(7, 4)]
    [InlineData(4, 7)]
    [InlineData(40, 40)]
    public void Operations_WhenEntriesAreRandom_AgreeWithADenseMatrix(int rows, int columns)
    {
        var random = new Random(rows);
        var dense = Matrix<double>.Create(rows, columns, (_, _) => random.Next(5) == 0 ? random.NextDouble() - 0.5 : 0);
        var sparse = Sparse(dense);
        var x = Vector<double>.Create(columns, _ => random.NextDouble());
        var y = Vector<double>.Create(rows, _ => random.NextDouble());

        AssertClose(dense, sparse.ToMatrix(), 0);
        Assert.Equal(dense.Diagonal().ToArray(), sparse.Diagonal().ToArray());
        AssertClose((dense * x).AsSpan(), sparse * x, 1e-14);
        AssertClose((dense.Transpose() * y).AsSpan(), sparse.Transpose() * y, 1e-14);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 3)]
    [InlineData(3, 0)]
    [InlineData(3, 2)]
    public void Operations_WhenThereAreNoEntries_GiveZeros(int rows, int columns)
    {
        var empty = SparseMatrix<double>.Create(rows, columns, []);

        Assert.Equal((rows, columns), (empty.Rows, empty.Columns));
        Assert.Equal(new double[rows], (empty * new Vector<double>(columns)).ToArray());
        Assert.Equal((columns, rows), (empty.Transpose().Rows, empty.Transpose().Columns));
        Assert.Equal(new double[Math.Min(rows, columns)], empty.Diagonal().ToArray());
    }

    [Theory]
    [InlineData(4, 0)]
    [InlineData(-1, 0)]
    [InlineData(0, 3)]
    [InlineData(0, -1)]
    public void Entries_WhenOutsideTheMatrix_AreRefusedWithTheirPlace(int row, int column)
    {
        // column 3 of row 0 must not be read as the first entry of the next row
        var place = $"Row {row}, column {column} is outside a matrix with 4 rows and 3 columns";

        var error = Assert.Throws<ArgumentException>(
            "entries", () => SparseMatrix<int>.Create(4, 3, [(0, 0, 1), (row, column, 1)]));

        Assert.StartsWith(place, error.Message);
        Assert.Equal(place, Assert.Throws<IndexOutOfRangeException>(() => Example[row, column]).Message);
    }

    [Fact]
    public void Create_WhenSizeIsNegativeOrEntriesAreNull_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>("rows", () => SparseMatrix<int>.Create(-1, 1, []));
        Assert.Throws<ArgumentOutOfRangeException>("columns", () => SparseMatrix<int>.Create(1, -1, []));
        Assert.Throws<ArgumentNullException>("entries", () => SparseMatrix<int>.Create(1, 1, null!));
    }

    [Fact]
    public void Multiply_WhenVectorHasTheWrongLength_Throws()
    {
        var error = Assert.Throws<ArgumentException>(() => Example * new Vector<int>(4));

        Assert.StartsWith("Vector must have 3 values", error.Message);
    }

    private static SparseMatrix<double> Sparse(Matrix<double> a) => SparseMatrix<double>.Create(
        a.Rows, a.Columns,
        from i in Enumerable.Range(0, a.Rows)
        from j in Enumerable.Range(0, a.Columns)
        where a[i, j] != 0
        select (i, j, a[i, j]));
}
