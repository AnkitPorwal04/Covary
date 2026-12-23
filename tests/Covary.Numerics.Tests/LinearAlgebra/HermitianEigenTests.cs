using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class HermitianEigenTests
{
    private static readonly Complex I = Complex.ImaginaryOne;

    // [1, i] has length root(1 + |i|^2) = root(2), so dividing by it gives entries of this size
    private static readonly double Half = Math.Sqrt(0.5);

    [Fact]
    public void Factorize_WhenGivenTheSpinAlongY_ReturnsUpAndDown()
    {
        // [0, -i; i, 0] * [1, i] = [-i * i, i] = [1, i], and [0, -i; i, 0] * [1, -i] = [i * i, i] = -[1, -i]
        var eigen = HermitianEigen.Factorize(Matrix<Complex>.From([[0, -I], [I, 0]]));

        AssertClose([1, -1], eigen.Values, 1e-15);
        AssertNear([Half, Half * I], eigen.Vectors.Column(0), 1e-15);
        AssertNear([Half, -Half * I], eigen.Vectors.Column(1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenEntriesOfAVectorDiffer_MakesTheLargestRealAndPositive()
    {
        // [4, 2i; -2i, 1] * [2, -i] = [10, -5i] = 5 * [2, -i], and [4, 2i; -2i, 1] * [-i, 2] = [0, 0]
        // both have length root(5). Forgetting a conjugate would give [2, i]
        var eigen = HermitianEigen.Factorize(Matrix<Complex>.From([[4, 2 * I], [-2 * I, 1]]));

        var length = Math.Sqrt(5);
        AssertClose([5, 0], eigen.Values, 1e-15);
        AssertNear([2 / length, -I / length], eigen.Vectors.Column(0), 1e-15);
        AssertNear([-I / length, 2 / length], eigen.Vectors.Column(1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenGivenThreeRows_AgreesWithHighPrecisionValues()
    {
        // the values and the vector were worked out separately with 40 digits, using mpmath
        var a = Matrix<Complex>.From([[2, 1 - I, 2 * I], [1 + I, -1, 3 + I], [-2 * I, 3 - I, 1]]);

        var eigen = HermitianEigen.Factorize(a);

        AssertClose([3 + Math.Sqrt(2), 3 - Math.Sqrt(2), -4], eigen.Values, 1e-14);
        AssertNear(
            [
                new Complex(0.246425685750903865, 0.5438878020793651),
                new Complex(0.322980331617239919, 0.27194390103968255),
                0.68204886938342712
            ],
            eigen.Vectors.Column(0), 1e-14);
    }

    [Fact]
    public void Factorize_WhenAValueIsRepeated_StillReturnsOrthonormalVectors()
    {
        // I + v * v^H, where v = [1, i, 1 + i] has |v|^2 = 4: along v the value is 1 + 4, and at right angles to it 1
        Vector<Complex> v = [1, I, 1 + I];
        var a = Matrix<Complex>.Create(3, 3, (i, j) => (i == j ? 1 : 0) + v[i] * Complex.Conjugate(v[j]));

        var eigen = HermitianEigen.Factorize(a);

        AssertClose([5, 1, 1], eigen.Values, 1e-14);
        AssertRebuilds(a, eigen, 1e-14);
        AssertOrthonormal(eigen.Vectors, 1e-14);
    }

    [Fact]
    public void Factorize_WhenMatricesAreRandom_AgreesWithARealMatrixOfTwiceTheSize()
    {
        // (B + i * C) * (x + i * y) = (B * x - C * y) + i * (C * x + B * y), so [B, -C; C, B] is a real symmetric
        // matrix that does the same, and has every value twice
        var random = new Random(1);
        for (var n = 1; n <= 20; n++)
        {
            var b = Matrix<Complex>.Create(n, n, (_, _) => new Complex(random.NextDouble(), random.NextDouble() - 0.5));
            var a = b + ConjugateTranspose(b);
            var real = Matrix<double>.Create(2 * n, 2 * n, (i, j) =>
            {
                var entry = a[i % n, j % n];
                return i < n == j < n ? entry.Real : i < n ? -entry.Imaginary : entry.Imaginary;
            });

            var eigen = HermitianEigen.Factorize(a);

            var twice = SymmetricEigen<double>.Factorize(real).Values;
            AssertClose(Vector<double>.Create(n, k => twice[2 * k]), eigen.Values, 1e-13);
            AssertRebuilds(a, eigen, 1e-13);
            AssertOrthonormal(eigen.Vectors, 1e-13);
        }
    }

    [Fact]
    public void Factorize_WhenMatrixIsReal_AgreesWithSymmetricEigen()
    {
        var a = Matrix<double>.From([[4, 1, -2], [1, 2, 0], [-2, 0, 3]]);

        var eigen = HermitianEigen.Factorize(Matrix<Complex>.Create(3, 3, (i, j) => a[i, j]));

        var expected = SymmetricEigen<double>.Factorize(a);
        AssertClose(expected.Values, eigen.Values, 1e-14);
        AssertNear(expected.Vectors.Column(0).ToArray().Select(x => (Complex)x), eigen.Vectors.Column(0), 1e-14);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-12)]
    [InlineData(1e8)]
    public void Factorize_WhenUnitsDiffer_StillFindsTheVectorsOfTheSmallValues(double unit)
    {
        // [2, -i; i, 2] is 2 * I plus the spin along y, so it has the values 3 and 1. The first variable is on its own
        var small = unit * unit;
        var a = Matrix<Complex>.From([[1, 0, 0], [0, 2 * small, -I * small], [0, I * small, 2 * small]]);

        var eigen = HermitianEigen.Factorize(a);

        var first = unit < 1 ? 1 : 0; // where the pair starts, from the largest value to the smallest
        Assert.Equal(3, eigen.Values[first] / small, 1e-14);
        Assert.Equal(1, eigen.Values[first + 1] / small, 1e-14);
        AssertNear([0, Half, Half * I], eigen.Vectors.Column(first), 1e-15);
        AssertNear([0, Half, -Half * I], eigen.Vectors.Column(first + 1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenMatrixIsDiagonal_SortsItWithoutRounding()
    {
        var eigen = HermitianEigen.Factorize(Matrix<Complex>.From([[-3, 0], [0, 49]]));

        AssertClose([49, -3], eigen.Values, 0);
        AssertNear([0, 1], eigen.Vectors.Column(0), 0);
        AssertNear([1, 0], eigen.Vectors.Column(1), 0);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void Factorize_WhenThereIsNothingInTheMatrix_ReturnsZeros(int size)
    {
        var eigen = HermitianEigen.Factorize(new Matrix<Complex>(size, size));

        AssertClose(new double[size], eigen.Values, 0);
        AssertOrthonormal(eigen.Vectors, 0);
    }

    [Fact]
    public void Factorize_WhenOnlyRoundingBreaksTheSymmetry_UsesTheLowerHalf()
    {
        // 1e-7 is only 1e-13 of the largest entry. The lower half gives 1e6 + 1 and 1e6 - 1
        var a = Matrix<Complex>.From([[1e6, -I * (1 + 1e-7)], [I, 1e6 + 1e-7 * I]]);

        AssertClose([1e6 + 1, 1e6 - 1], HermitianEigen.Factorize(a).Values, 1e-9);
    }

    [Fact]
    public void Factorize_WhenTheDiagonalIsOnlyRounding_StillWorks()
    {
        // V * D * V^H is a again, but its diagonal is about 1e-16 and not 0, and its halves differ by as much
        var a = Matrix<Complex>.From([[0, 1 - I, 0.3], [1 + I, 0, 0.7 * I], [0.3, -0.7 * I, 0]]);
        var eigen = HermitianEigen.Factorize(a);
        var scaled = Matrix<Complex>.Create(3, 3, (i, k) => eigen.Vectors[i, k] * eigen.Values[k]);

        var again = HermitianEigen.Factorize(scaled * ConjugateTranspose(eigen.Vectors));

        AssertClose(eigen.Values, again.Values, 1e-14);
    }

    [Fact]
    public void Factorize_WhenCalled_LeavesInputUnchanged()
    {
        var a = Matrix<Complex>.From([[0, -I], [I, 0]]);

        HermitianEigen.Factorize(a);

        AssertRows(a, [0, -I], [I, 0]);
    }

    [Fact]
    public void Factorize_WhenMatrixIsNotHermitian_SaysWhatIsWrong()
    {
        // symmetric, but without the conjugate
        AssertRefuses([[1, I], [I, 1]], "entry (1, 0) is <0; 1>, but (0, 1) is <0; 1>, and not its conjugate");
        AssertRefuses([[1, 0], [0, 1 + 2 * I]], "entry (1, 1) is <1; 2>, but the diagonal must be real");
        AssertRefuses([[1, 0], [new Complex(double.NaN, 0), 1]], "Entry (1, 0) is <NaN; 0>");
        AssertRefuses([[1, 0]], "Matrix must be square");

        static void AssertRefuses(Complex[][] rows, string message)
        {
            var a = Matrix<Complex>.From(rows);
            var error = Assert.Throws<ArgumentException>("a", () => HermitianEigen.Factorize(a));
            Assert.Contains(message, error.Message);
        }
    }

    private static void AssertRebuilds(Matrix<Complex> a, HermitianEigen eigen, double tolerance)
    {
        // V * D scales each column of V by its value
        var scaled = Matrix<Complex>.Create(a.Rows, a.Rows, (i, k) => eigen.Vectors[i, k] * eigen.Values[k]);
        AssertNear(a, scaled * ConjugateTranspose(eigen.Vectors), tolerance);
    }

    private static void AssertOrthonormal(Matrix<Complex> vectors, double tolerance) =>
        AssertNear(Matrix<Complex>.Identity(vectors.Columns), ConjugateTranspose(vectors) * vectors, tolerance);

    private static Matrix<Complex> ConjugateTranspose(Matrix<Complex> a) =>
        Matrix<Complex>.Create(a.Columns, a.Rows, (i, j) => Complex.Conjugate(a[j, i]));

    private static void AssertNear(Matrix<Complex> expected, Matrix<Complex> actual, double tolerance)
    {
        for (var j = 0; j < expected.Columns; j++)
        {
            AssertNear(expected.Column(j).ToArray(), actual.Column(j), tolerance);
        }
    }

    private static void AssertNear(IEnumerable<Complex> expected, Vector<Complex> actual, double tolerance) =>
        Assert.InRange((Vector<Complex>.From([.. expected]) - actual).Norm, 0, tolerance);
}
