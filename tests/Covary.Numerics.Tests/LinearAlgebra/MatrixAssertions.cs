using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.LinearAlgebra;

internal static class MatrixAssertions
{
    /// <summary>Checks the size and every entry, exactly.</summary>
    public static void AssertRows<T>(Matrix<T> actual, params T[][] expected) where T : System.Numerics.INumberBase<T>
    {
        Assert.Equal((expected.Length, expected[0].Length), (actual.Rows, actual.Columns));

        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual.Row(i).ToArray());
        }
    }

    public static void AssertClose(ReadOnlySpan<double> expected, ReadOnlySpan<double> actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);

        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], tolerance);
        }
    }

    public static void AssertClose(Matrix<double> expected, Matrix<double> actual, double tolerance)
    {
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));

        for (var i = 0; i < expected.Rows; i++)
        {
            AssertClose(expected.Row(i), actual.Row(i), tolerance);
        }
    }
}
