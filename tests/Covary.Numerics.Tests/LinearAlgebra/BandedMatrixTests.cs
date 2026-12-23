using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class BandedMatrixTests
{
    // [ 1 2 3 0 ]
    // [ 4 5 6 7 ]
    // [ 0 8 9 1 ]
    // [ 0 0 2 3 ]
    private static BandedMatrix<int> Example()
    {
        int[,] entries = { { 1, 2, 3, -1 }, { 4, 5, 6, 7 }, { -1, 8, 9, 1 }, { -1, -1, 2, 3 } };

        return BandedMatrix<int>.Create(4, below: 1, above: 2, (i, j) => entries[i, j]);
    }

    [Fact]
    public void Create_WhenGivenWorkedExample_AsksOnlyForTheBand()
    {
        var a = Example();

        Assert.Equal((4, 4, 1, 2), (a.Rows, a.Columns, a.Below, a.Above));
        AssertRows(a.ToMatrix(), [1, 2, 3, 0], [4, 5, 6, 7], [0, 8, 9, 1], [0, 0, 2, 3]);
        Assert.Equal("(4 by 4, with a band of 1 below the diagonal and 2 above it)", a.ToString());
    }

    [Fact]
    public void Multiply_WhenGivenWorkedExample_AddsUpEachRow()
    {
        Assert.Equal([321, 7654, 1980, 3200], (Example() * [1, 10, 100, 1000]).ToArray());
        Assert.Throws<ArgumentException>(() => Example() * [1, 2, 3]);
    }

    [Fact]
    public void Multiply_WhenTheBandIsWiderThanTheMatrix_AgreesWithADenseMatrix()
    {
        var a = BandedMatrix<int>.Create(3, below: 5, above: 4, (i, j) => 10 * i + j);

        AssertRows(a.ToMatrix(), [0, 1, 2], [10, 11, 12], [20, 21, 22]);
        Assert.Equal((a.ToMatrix() * [1, 2, 3]).ToArray(), (a * [1, 2, 3]).ToArray());
    }

    [Fact]
    public void Indexer_WhenSet_ChangesOnlyTheBand()
    {
        var a = Example();

        a[1, 0] = 40;

        Assert.Equal((40, 0), (a[1, 0], a[2, 0]));
        var error = Assert.Throws<IndexOutOfRangeException>(() => a[2, 0] = 1);
        Assert.Contains("Row 2, column 0 is outside the band", error.Message);
    }

    [Theory]
    [InlineData(-1, 0)]
    [InlineData(0, -1)]
    [InlineData(4, 3)]
    [InlineData(3, 4)]
    public void Indexer_WhenOutsideTheMatrix_Throws(int row, int column)
    {
        Assert.Throws<IndexOutOfRangeException>(() => Example()[row, column]);
        Assert.Throws<IndexOutOfRangeException>(() => Example()[row, column] = 1);
    }

    [Theory]
    [InlineData(-1, 1, 1, "size")]
    [InlineData(3, -1, 1, "below")]
    [InlineData(3, 1, -1, "above")]
    public void Constructor_WhenANumberIsNegative_NamesIt(int size, int below, int above, string name)
    {
        Assert.Throws<ArgumentOutOfRangeException>(name, () => new BandedMatrix<double>(size, below, above));
    }
}
