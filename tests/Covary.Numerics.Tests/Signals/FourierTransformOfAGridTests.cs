using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.Signals;

public class FourierTransformOfAGridTests
{
    /// <summary>One value, one row, one column, primes, different factors, and a prime factor above 175.</summary>
    public static TheoryData<int, int> Sizes => new()
    {
        { 1, 1 }, { 1, 8 }, { 7, 1 }, { 7, 11 }, { 8, 8 }, { 6, 10 }, { 3, 211 }, { 211, 2 }
    };

    [Fact]
    public void Forward_WhenGridIsTwoByTwo_MatchesHandWorking()
    {
        // the four waves are [1, 1; 1, 1], [1, -1; 1, -1], [1, 1; -1, -1] and [1, -1; -1, 1]
        // 1 + 2 + 3 + 4 = 10, 1 - 2 + 3 - 4 = -2, 1 + 2 - 3 - 4 = -4 and 1 - 2 - 3 + 4 = 0
        var grid = Matrix<Complex>.From([[1, 2], [3, 4]]);

        var transform = FourierTransform.Forward(grid);

        AssertRows(transform, [10, -2], [-4, 0]);
        AssertRows(FourierTransform.Inverse(transform), [1, 2], [3, 4]);
    }

    [Fact]
    public void Forward_WhenGridIsNotSquare_MatchesNumPy()
    {
        // from numpy.fft.fft2([[3, 1, 4], [1, 5, 9]])
        // by hand, entry (0, 1) is the transform of the column totals 4, 6 and 13: 4 - (6 + 13) / 2 = -5.5, and
        // (13 - 6) * root(3) / 2 = 6.06 for the imaginary part
        var expected = Matrix<Complex>.From([
            [23, new(-5.5, 6.06217782649107), new(-5.5, -6.06217782649107)],
            [-7, new(6.5, -0.8660254037844384), new(6.5, 0.8660254037844384)]
        ]);

        AssertClose(expected, FourierTransform.Forward(Matrix<Complex>.From([[3, 1, 4], [1, 5, 9]])));
    }

    [Theory]
    [MemberData(nameof(Sizes))]
    public void Forward_WhenSizeVaries_GivesTheDoubleSum(int rows, int columns)
    {
        var grid = RandomGrid(rows, columns);

        var expected = Matrix<Complex>.Create(rows, columns, (k, l) =>
        {
            var sum = Complex.Zero;
            for (var s = 0; s < rows; s++)
            {
                for (var t = 0; t < columns; t++)
                {
                    var turns = (double)(k * s % rows) / rows + (double)(l * t % columns) / columns;
                    sum += grid[s, t] * Complex.FromPolarCoordinates(1, -2 * Math.PI * turns);
                }
            }

            return sum;
        });

        AssertClose(expected, FourierTransform.Forward(grid));
    }

    [Theory]
    [MemberData(nameof(Sizes))]
    public void Inverse_WhenSizeVaries_ReturnsTheGrid(int rows, int columns)
    {
        var grid = RandomGrid(rows, columns);

        AssertClose(grid, FourierTransform.Inverse(FourierTransform.Forward(grid)));
    }

    [Theory]
    [MemberData(nameof(Sizes))]
    public void Forward_KeepsTheSumOfSquares_ApartFromTheNumberOfValues(int rows, int columns)
    {
        // Parseval's identity: sum(|grid|^2) = sum(|transform|^2) / (rows * columns)
        var grid = RandomGrid(rows, columns);

        var ratio = SumOfSquares(FourierTransform.Forward(grid)) / (rows * columns) / SumOfSquares(grid);

        Assert.Equal(1, ratio, 1e-14);
    }

    [Theory]
    [InlineData(0, 0, 0, 0)] // a constant
    [InlineData(1, 2, 1, 2)]
    [InlineData(-2, 3, 4, 3)] // 6 - 2
    [InlineData(3, -1, 3, 7)] // 8 - 1
    public void Forward_WhenGridIsOneWave_FillsOnlyItsEntry(int down, int across, int row, int column)
    {
        const int rows = 6;
        const int columns = 8;
        var wave = Matrix<Complex>.Create(rows, columns, (s, t) => Complex.FromPolarCoordinates(
            1, 2 * Math.PI * ((double)down * s / rows + (double)across * t / columns)));
        var expected = new Matrix<Complex>(rows, columns) { [row, column] = rows * columns };

        AssertClose(expected, FourierTransform.Forward(wave));
    }

    [Fact]
    public void Forward_WhenAMapHasRipples_FindsTheirFrequencies()
    {
        // heights every 5 metres, with 0.04 ripples a metre to the north and 0.02 to the east, and 3 metres high
        const int rows = 20;
        const int columns = 30;
        const double spacing = 5;
        var map = Matrix<Complex>.Create(rows, columns, (s, t) =>
            3 * Math.Cos(2 * Math.PI * (0.04 * s * spacing + 0.02 * t * spacing)));

        var transform = FourierTransform.Forward(map);

        // k / (rows * spacing) = 0.04 gives k = 4, and l / (columns * spacing) = 0.02 gives l = 3
        // a real wave is half wave (4, 3) and half wave (-4, -3), which is in row 20 - 4 and column 30 - 3
        const double half = 3 / 2.0 * rows * columns;
        AssertClose(new Matrix<Complex>(rows, columns) { [4, 3] = half, [16, 27] = half }, transform);
    }

    [Fact]
    public void Transform_WhenThereAreNoValues_ThrowsArgumentException()
    {
        foreach (var empty in new[] { new Matrix<Complex>(0, 0), new Matrix<Complex>(0, 3), new Matrix<Complex>(3, 0) })
        {
            Assert.Throws<ArgumentException>("grid", () => FourierTransform.Forward(empty));
            Assert.Throws<ArgumentException>("transform", () => FourierTransform.Inverse(empty));
        }
    }

    [Fact]
    public void Transform_WhenAValueIsNotFinite_NamesItsPosition()
    {
        var grid = Matrix<Complex>.From([[1, 2], [new Complex(0, double.NaN), 4]]);

        var forward = Assert.Throws<ArgumentException>("grid", () => FourierTransform.Forward(grid));
        var inverse = Assert.Throws<ArgumentException>("transform", () => FourierTransform.Inverse(grid));

        Assert.Contains("(1, 0)", forward.Message);
        Assert.Contains("(1, 0)", inverse.Message);
    }

    private static Matrix<Complex> RandomGrid(int rows, int columns)
    {
        var random = new Random(1);

        return Matrix<Complex>.Create(
            rows, columns, (_, _) => new Complex(random.NextDouble() - 0.5, random.NextDouble() - 0.5));
    }

    /// <summary>Allows an error of 1e-14 of the root of the sum of squares, as for a signal.</summary>
    private static void AssertClose(Matrix<Complex> expected, Matrix<Complex> actual)
    {
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        Assert.Equal(0, Math.Sqrt(SumOfSquares(actual - expected) / SumOfSquares(expected)), 1e-14);
    }

    private static double SumOfSquares(Matrix<Complex> matrix)
    {
        var sum = 0.0;
        for (var i = 0; i < matrix.Rows; i++)
        {
            foreach (var value in matrix.Row(i))
            {
                sum += value.Real * value.Real + value.Imaginary * value.Imaginary;
            }
        }

        return sum;
    }
}
