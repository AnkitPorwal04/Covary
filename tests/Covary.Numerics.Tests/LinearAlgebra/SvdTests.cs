using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class SvdTests
{
    // [1, 1] and [1, -1] have length root(2), so dividing by it gives entries of this size
    private static readonly double Half = Math.Sqrt(0.5);

    [Fact]
    public void Factorize_WhenGivenWorkedExample_ReturnsValuesAndVectors()
    {
        // [3 0; 4 5] * [1, 1] = [3, 9] and [3 0; 4 5] * [1, -1] = [3, -1], which are orthogonal: 3 * 3 - 9 * 1 = 0
        // the lengths go from root(2) to root(90) and root(10), so the values are root(45) and root(5)
        var svd = Svd<double>.Factorize(Matrix<double>.From([[3, 0], [4, 5]]));

        AssertClose([Math.Sqrt(45), Math.Sqrt(5)], svd.Values, 1e-14);
        AssertClose([Half, Half], svd.RightVectors.Column(0), 1e-15);
        AssertClose([Half, -Half], svd.RightVectors.Column(1), 1e-15);
        AssertClose([3 / Math.Sqrt(90), 9 / Math.Sqrt(90)], svd.LeftVectors.Column(0), 1e-15);
        AssertClose([3 / Math.Sqrt(10), -1 / Math.Sqrt(10)], svd.LeftVectors.Column(1), 1e-15);
        Assert.Equal(2, svd.Rank);
    }

    [Fact]
    public void Factorize_WhenMatrixIsWide_ReturnsAValueForEachRow()
    {
        // A * [1, 1, 0] = [5, 5], and the lengths are root(2) and 5 * root(2), so the value is 5
        // A * [1, -1, 4] = [9, -9], and the lengths are root(18) and 9 * root(2), so the value is 3
        var svd = Svd<double>.Factorize(Matrix<double>.From([[3, 2, 2], [2, 3, -2]]));

        var length = Math.Sqrt(18);
        AssertClose([5, 3], svd.Values, 1e-14);
        AssertClose([Half, Half], svd.LeftVectors.Column(0), 1e-15);
        AssertClose([Half, -Half], svd.LeftVectors.Column(1), 1e-15);
        AssertClose([Half, Half, 0], svd.RightVectors.Column(0), 1e-15);
        AssertClose([1 / length, -1 / length, 4 / length], svd.RightVectors.Column(1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenMatrixIsTall_AgreesWithHighPrecisionValues()
    {
        // the expected values were worked out separately with 50 digits, using svd_r in mpmath 1.3
        // the middle one is exact: A * [4, 0, 3] = [4, 18, 3, -1], and 350 / 25 = 14
        var svd = Svd<double>.Factorize(Matrix<double>.From([[1, 2, 0], [3, -1, 2], [0, 4, 1], [2, 2, -3]]));

        AssertClose([5.1897046518717472, 3.7416573867739414, 3.4737538235086186], svd.Values, 1e-14);
        AssertClose(
            [0.40114068757734662, -0.16582880250981365, 0.66331521003925461, 0.60958993525050457],
            svd.LeftVectors.Column(0), 1e-14);
        AssertClose(
            [0.21635800606571075, 0.93272184315473810, -0.28847734142094767], svd.RightVectors.Column(0), 1e-14);
        AssertClose([0.8, 0, 0.6], svd.RightVectors.Column(1), 1e-14);
    }

    [Theory]
    [InlineData(30, 20)]
    [InlineData(20, 30)]
    public void Factorize_WhenGivenManyEntries_RebuildsTheMatrix(int rows, int columns)
    {
        var a = Matrix<double>.Create(rows, columns, (i, j) => Math.Sin(i * j) + Math.Cos(i + 2 * j));

        var svd = Svd<double>.Factorize(a);

        AssertRebuilds(a, svd, 1e-13);
        Assert.Equal(svd.Values.AsSpan().ToArray().OrderDescending(), svd.Values.AsSpan().ToArray());
    }

    [Fact]
    public void Factorize_WhenMatrixIsWellBehaved_AgreesWithTheEigenvaluesOfItsSquare()
    {
        // A^T * A = V * S * U^T * U * S * V^T = V * S^2 * V^T, so its eigenvalues are the squares of the values
        var a = Matrix<double>.Create(12, 8, (i, j) => Math.Sin(i * j + 1) + (i == j ? 3 : 0));

        var svd = Svd<double>.Factorize(a);
        var eigen = SymmetricEigen<double>.Factorize(a.Transpose() * a);

        AssertClose(eigen.Values.AsSpan(), svd.Values.PointwiseMultiply(svd.Values), 1e-12);
        AssertClose(eigen.Vectors, svd.RightVectors, 1e-12);
    }

    [Fact]
    public void Factorize_WhenSquaringLosesASmallValue_StillFindsIt()
    {
        // A * [1, -1] = [0, 1e-8, -1e-8], so one value is 1e-8, and the eigenvalue of A^T * A should be 1e-16
        // but 1 + 1e-16 rounds to 1, so A^T * A becomes [1 1; 1 1], which has the eigenvalue 0
        var a = Matrix<double>.From([[1, 1], [1e-8, 0], [0, 1e-8]]);

        Assert.Equal(0, SymmetricEigen<double>.Factorize(a.Transpose() * a).Values[1], 1e-18);
        AssertClose([Math.Sqrt(2), 1e-8], Svd<double>.Factorize(a).Values, 1e-15);
    }

    [Fact]
    public void Factorize_WhenColumnsAreNearlyDependent_AgreesWithHighPrecisionValues()
    {
        // the Hilbert matrix. The largest value is 1.5e10 times the smallest
        // the expected values were worked out separately with 50 digits, using svd_r in mpmath 1.3
        var a = Matrix<double>.Create(8, 8, (i, j) => 1.0 / (i + j + 1));

        var values = Svd<double>.Factorize(a).Values;

        AssertClose(
            [
                1.6959389969219494, 0.29812521131693071, 0.026212843578119051, 0.0014676881177418471,
                5.4369433697508963e-5, 1.2943320918741793e-6, 1.7988737460063012e-8, 1.1115389694888082e-10
            ],
            values, 1e-15);
    }

    [Fact]
    public void Values_WhenOnlyTheLargestIsKept_GiveTheClosestMatrixOfRankOne()
    {
        // U * S * V^T is 5 * [1, 1] * [1, 1, 0]^T / 2 + 3 * [1, -1] * [1, -1, 4]^T / 6, and this keeps the first part
        var a = Matrix<double>.From([[3, 2, 2], [2, 3, -2]]);
        var svd = Svd<double>.Factorize(a);

        var kept = Matrix<double>.Create(2, 2, (i, j) => i == j && i < 1 ? svd.Values[i] : 0);
        var closest = svd.LeftVectors * kept * svd.RightVectors.Transpose();

        // the difference is [0.5, -0.5, 2; -0.5, 0.5, -2], whose squares add up to 9, the square of the value left out
        AssertClose(Matrix<double>.From([[2.5, 2.5, 0], [2.5, 2.5, 0]]), closest, 1e-14);
        AssertClose([3, 0], Svd<double>.Factorize(a - closest).Values, 1e-14);
    }

    [Fact]
    public void Factorize_WhenGivenCenteredData_FindsThePrincipalComponents()
    {
        // each row is how far one point is from the mean, in x and in y. The covariance is A^T * A / (4 - 1), which is
        // [10 8; 8 10] / 3, with the variances 6 along [1, 1] and 2 / 3 along [1, -1]
        // so the values are root(3 * 6) and root(3 * 2 / 3)
        var svd = Svd<double>.Factorize(Matrix<double>.From([[2, 1], [-2, -1], [1, 2], [-1, -2]]));

        AssertClose([Math.Sqrt(18), Math.Sqrt(2)], svd.Values, 1e-14);
        AssertClose([Half, Half], svd.RightVectors.Column(0), 1e-15);
        AssertClose([Half, -Half], svd.RightVectors.Column(1), 1e-15);
    }

    [Fact]
    public void Rank_WhenAValueIsSetToZero_IsStillThatOfTheMatrix()
    {
        // the usual way to find the closest matrix of rank 1
        var svd = Svd<double>.Factorize(Matrix<double>.From([[3, 0], [4, 5]]));

        svd.Values[1] = 0;

        Assert.Equal(2, svd.Rank);
    }

    [Fact]
    public void Rank_WhenOneRowIsMadeFromTheOthers_IsOneLess()
    {
        // row 2 is 2 * row 1 - row 0, and A * [-1, 2, -1] = 0, so that direction is squashed flat
        var a = Matrix<double>.From([[1, 2, 3], [4, 5, 6], [7, 8, 9]]);

        var svd = Svd<double>.Factorize(a);

        Assert.Equal(2, svd.Rank);
        Assert.Equal(0, svd.Values[2]);
        var length = Math.Sqrt(6);
        AssertClose([-1 / length, 2 / length, -1 / length], svd.RightVectors.Column(2), 1e-14);
        AssertRebuilds(a, svd, 1e-14);
    }

    [Theory]
    [InlineData(12, 9)]
    [InlineData(9, 12)]
    public void Rank_WhenColumnsAreMadeFromTwo_IsTwo(int rows, int columns)
    {
        // every column is a mix of [1, 1, 1, ...] and [0, 1, 4, 9, ...], so 7 of the 9 values are 0
        // nothing decides their directions, but those still have to be orthogonal
        var a = Matrix<double>.Create(rows, columns, (i, j) => Math.Cos(j) + i * i * Math.Sin(j));

        var svd = Svd<double>.Factorize(a);

        Assert.Equal(2, svd.Rank);
        AssertRebuilds(a, svd, 1e-12);
    }

    [Theory]
    [InlineData(1e-12, 2)]
    [InlineData(6e-15, 2)]
    [InlineData(3e-15, 1)]
    [InlineData(1e-20, 1)]
    public void Rank_WhenAValueIsSmall_ComparesItWithRoundingError(double small, int expected)
    {
        // next to 1, doubles are 2.2e-16 apart. The limit is root(2 * 2) * 10 times that, or 4.4e-15
        var svd = Svd<double>.Factorize(Matrix<double>.From([[1, 0], [0, small]]));

        Assert.Equal(expected, svd.Rank);
    }

    [Fact]
    public void ConditionNumber_WhenColumnsAreAlmostEqual_SaysHowMuchAnErrorCanGrow()
    {
        // A * [1, 1] = 1.99 * [1, 1] and A * [1, -1] = 0.01 * [1, -1], so it is 1.99 / 0.01 = 199
        // moving b from [1.99, 1.99] to [2, 1.98] is a change of 0.01 / 1.99, or 1 / 199 of its length
        // it moves x from [1, 1] to [2, 0], a change as long as x itself
        var a = Matrix<double>.From([[1, 0.99], [0.99, 1]]);

        Assert.Equal(199, Svd<double>.Factorize(a).ConditionNumber, 1e-11);
        AssertClose([2, 1.98], a * Vector<double>.From([2, 0]), 1e-15);
    }

    [Fact]
    public void ConditionNumber_WhenColumnsAreNearlyDependent_AgreesWithHighPrecisionValue()
    {
        // the Hilbert matrix, rounded to doubles. The expected value was worked out with 50 digits, using mpmath
        // the smallest value is 1e-10, so an error of 1e-16 in it is a share of 1e-6
        var a = Matrix<double>.Create(8, 8, (i, j) => 1.0 / (i + j + 1));

        Assert.Equal(1, Svd<double>.Factorize(a).ConditionNumber / 15257575698.870047, 1e-5);
    }

    [Fact]
    public void ConditionNumber_WhenRoundingHidesTheSmallestValue_IsInfinite()
    {
        // [1 2 3; 4 5 6; 7 8 9] is singular, but in doubles its smallest value comes out near 1e-16
        AssertInfinite(Matrix<double>.From([[1, 2, 3], [4, 5, 6], [7, 8, 9]]));
        AssertInfinite(Matrix<double>.From([[1, 0], [0, 1e-20]]));
        AssertInfinite(new Matrix<double>(2, 2));

        static void AssertInfinite(Matrix<double> a) =>
            Assert.Equal(double.PositiveInfinity, Svd<double>.Factorize(a).ConditionNumber);
    }

    [Theory]
    [InlineData(1e-150)]
    [InlineData(1e150)]
    public void ConditionNumber_WhenUnitsChange_StaysTheSame(double unit)
    {
        var a = Matrix<double>.From([[1, 0.99], [0.99, 1]]) * unit;

        Assert.Equal(199, Svd<double>.Factorize(a).ConditionNumber, 1e-11);
    }

    [Fact]
    public void Factorize_WhenValuesAreEqual_StillReturnsOrthogonalVectors()
    {
        // both columns have length 5 and are orthogonal, so this turns a circle into a circle that is 5 times as large
        var a = Matrix<double>.From([[3, -4], [4, 3]]);

        var svd = Svd<double>.Factorize(a);

        AssertClose([5, 5], svd.Values, 1e-14);
        AssertRebuilds(a, svd, 1e-14);
    }

    [Fact]
    public void Factorize_WhenEveryEntryIsZero_ReturnsZerosAndTheAxes()
    {
        var svd = Svd<double>.Factorize(new Matrix<double>(3, 2));

        Assert.Equal(0, svd.Rank);
        AssertClose([0, 0], svd.Values, 0);
        AssertRows(svd.LeftVectors, [1, 0], [0, 1], [0, 0]);
        AssertRows(svd.RightVectors, [1, 0], [0, 1]);
    }

    [Fact]
    public void Factorize_WhenAnAxisIsAlreadyUsed_FillsUWithAnother()
    {
        // [1, 0] goes to [0, 3], so the first column of U is [0, 1], and only [1, 0] is orthogonal to that
        var svd = Svd<double>.Factorize(Matrix<double>.From([[0, 0], [3, 0]]));

        Assert.Equal([3, 0], svd.Values.AsSpan());
        AssertRows(svd.LeftVectors, [0, 1], [1, 0]);
    }

    [Fact]
    public void Factorize_WhenManyValuesAreZero_KeepsUOrthogonal()
    {
        // 50 random columns, each used twice, so half of the values are 0 and half of U is only filled in
        var random = new Random(1);
        var half = Matrix<float>.Create(100, 50, (_, _) => random.NextSingle());
        var a = Matrix<float>.Create(100, 100, (i, j) => half[i, j / 2]);

        var svd = Svd<float>.Factorize(a);
        var product = svd.LeftVectors.Transpose() * svd.LeftVectors;

        Assert.Equal(50, svd.Rank);
        for (var i = 0; i < 100; i++)
        {
            for (var j = 0; j < 100; j++) Assert.Equal(i == j ? 1 : 0, product[i, j], 5e-5f);
        }
    }

    [Fact]
    public void Factorize_WhenTheOnlyEntryIsNegative_ReversesTheLeftVector()
    {
        // -7 = -1 * 7 * 1, because a value is never negative
        var svd = Svd<double>.Factorize(Matrix<double>.From([[-7]]));

        AssertClose([7], svd.Values, 0);
        AssertRows(svd.LeftVectors, [-1]);
        AssertRows(svd.RightVectors, [1]);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(0, 3)]
    [InlineData(3, 0)]
    public void Factorize_WhenThereAreNoEntries_ReturnsNoValues(int rows, int columns)
    {
        var svd = Svd<double>.Factorize(new Matrix<double>(rows, columns));

        Assert.Equal(0, svd.Rank);
        Assert.Equal(0, svd.Values.Length);
        Assert.Equal(1, svd.ConditionNumber);
        Assert.Equal((rows, 0), (svd.LeftVectors.Rows, svd.LeftVectors.Columns));
        Assert.Equal((columns, 0), (svd.RightVectors.Rows, svd.RightVectors.Columns));
    }

    [Theory]
    [InlineData(1e-200)]
    [InlineData(1e200)] // its square is above the largest double
    public void Factorize_WhenUnitsChange_ChangesOnlyTheValues(double unit)
    {
        var a = Matrix<double>.From([[3, 0], [4, 5]]);

        var svd = Svd<double>.Factorize(a);
        var scaled = Svd<double>.Factorize(a * unit);

        AssertClose(svd.Values.AsSpan(), scaled.Values / unit, 1e-14);
        AssertClose(svd.LeftVectors, scaled.LeftVectors, 1e-15);
        AssertClose(svd.RightVectors, scaled.RightVectors, 1e-15);
    }

    [Theory]
    [InlineData(-1e-14)]
    [InlineData(0)]
    [InlineData(1e-14)]
    public void Factorize_WhenRoundingMovesTheLargestEntry_KeepsTheSign(double rounding)
    {
        // the first vector is close to [1, -1], and the rounding decides which entry is slightly larger
        var svd = Svd<double>.Factorize(Matrix<double>.From([[2, -1], [-1, 2 + rounding]]));

        AssertClose([Half, -Half], svd.RightVectors.Column(0), 1e-13);
        AssertClose([Half, -Half], svd.LeftVectors.Column(0), 1e-13);
    }

    [Fact]
    public void Factorize_WhenGivenFloats_AllowsForTheirRounding()
    {
        // row 2 is row 0 + row 1, but 0.1f + 0.7f only equals 0.8f to within rounding, which is 1e-7 for a float
        var a = Matrix<float>.From([[0.1f, 0.2f, 0.4f], [0.7f, 0.1f, 0.2f], [0.8f, 0.3f, 0.6f]]);

        var svd = Svd<float>.Factorize(a);

        Assert.Equal(2, svd.Rank);

        // the squares of the values add up to those of the entries: 0.01 + 0.04 + 0.16 + 0.49 + ... = 1.84
        Assert.Equal(1.84f, svd.Values.SquaredNorm, 1e-6f);
    }

    [Fact]
    public void Factorize_WhenCalled_LeavesInputUnchanged()
    {
        var a = Matrix<double>.From([[3, 2, 2], [2, 3, -2]]);

        Svd<double>.Factorize(a);

        AssertRows(a, [3, 2, 2], [2, 3, -2]);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Factorize_WhenAnEntryIsNotFinite_NamesItsPosition(double value)
    {
        var a = Matrix<double>.From([[1, 0, 2], [0, 1, value]]);

        var error = Assert.Throws<ArgumentException>("a", () => Svd<double>.Factorize(a));

        Assert.Contains("(1, 2)", error.Message);
    }

    /// <summary>Checks that U * S * V^T = A, and that U and V have orthogonal columns of length 1.</summary>
    private static void AssertRebuilds(Matrix<double> a, Svd<double> svd, double tolerance)
    {
        var (u, v) = (svd.LeftVectors, svd.RightVectors);
        var n = svd.Values.Length;
        var s = Matrix<double>.Create(n, n, (i, j) => i == j ? svd.Values[i] : 0);

        AssertClose(a, u * s * v.Transpose(), tolerance);
        AssertClose(Matrix<double>.Identity(n), u.Transpose() * u, tolerance);
        AssertClose(Matrix<double>.Identity(n), v.Transpose() * v, tolerance);
    }
}
