using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class GeneralizedSymmetricEigenTests
{
    [Fact]
    public void Factorize_WhenTwoWeightsHangOnSprings_FindsHowTheySwing()
    {
        // 2 kg on a spring of 4 N/m, and 1 kg below it on one of 2 N/m. The upper weight feels both springs
        var stiffness = Matrix<double>.From([[4 + 2, -2], [-2, 2]]);
        var mass = Matrix<double>.From([[2, 0], [0, 1]]);

        var swings = GeneralizedSymmetricEigen<double>.Factorize(stiffness, mass);

        // against each other: K * [1, -1] = [8, -4] = 4 * M * [1, -1]
        // together, the lower one twice as far: K * [1, 2] = [2, 2] = 1 * M * [1, 2]
        AssertClose([4, 1], swings.Values, 1e-14);

        // x^T * M * x is 2 + 1 = 3 for the first, and 2 + 4 = 6 for the second
        AssertClose([1 / Math.Sqrt(3), -1 / Math.Sqrt(3)], swings.Vectors.Column(0), 1e-15);
        AssertClose([1 / Math.Sqrt(6), 2 / Math.Sqrt(6)], swings.Vectors.Column(1), 1e-15);
    }

    [Fact]
    public void Factorize_WhenGivenFourRows_AgreesWithHighPrecisionValues()
    {
        // the expected values were worked out separately with 40 digits, using mpmath
        var a = Matrix<double>.From([[4, 1, -2, 2], [1, 2, 0, 1], [-2, 0, 3, -2], [2, 1, -2, -1]]);
        var b = Matrix<double>.From([[5, 2, 1, 0], [2, 4, 1, 1], [1, 1, 3, -1], [0, 1, -1, 2]]);

        var eigen = GeneralizedSymmetricEigen<double>.Factorize(a, b);

        AssertClose(
            [2.03162690276856919, 0.531688864788714813, 0.297719283701005432, -2.30103505125828944],
            eigen.Values, 1e-14);
        AssertClose(
            [-0.356667660999084412, 0.0642409836909455954, 0.4209049680714642, -0.151344601310731308],
            eigen.Vectors.Column(0), 1e-14);
        AssertClose(
            [0.00717206440942985893, -0.372387726631354504, 0.483566053261567651, 0.91468385132882138],
            eigen.Vectors.Column(3), 1e-14);
    }

    [Fact]
    public void Factorize_WhenEntriesOfAVectorDiffer_MakesTheLargestPositive()
    {
        // B = L * L^T with L = [1, 0; 3, 1], and A = L * [34, 12; 12, 41] * L^T. The matrix in the middle has the
        // values 50 for y = [3, 4] / 5 and 25 for y = [4, -3] / 5
        // x = [y_0 - 3 * y_1, y_1] is [-9, 4] / 5 for the first, so its sign has to change, and [13, -3] / 5
        var a = Matrix<double>.From([[34, 114], [114, 419]]);
        var b = Matrix<double>.From([[1, 3], [3, 10]]);

        var eigen = GeneralizedSymmetricEigen<double>.Factorize(a, b);

        AssertClose([50, 25], eigen.Values, 1e-12);
        AssertClose([9.0 / 5, -4.0 / 5], eigen.Vectors.Column(0), 1e-13);
        AssertClose([13.0 / 5, -3.0 / 5], eigen.Vectors.Column(1), 1e-13);
    }

    [Fact]
    public void Factorize_WhenBIsTheIdentity_AgreesWithSymmetricEigen()
    {
        var a = Matrix<double>.Create(20, 20, (i, j) => Math.Sin(i * j) + Math.Cos(i + j));

        var eigen = GeneralizedSymmetricEigen<double>.Factorize(a, Matrix<double>.Identity(20));

        var expected = SymmetricEigen<double>.Factorize(a);
        AssertClose(expected.Values, eigen.Values, 1e-14);
        AssertClose(expected.Vectors, eigen.Vectors, 1e-13);
    }

    [Fact]
    public void Factorize_WhenAIsAMultipleOfB_GivesEqualValuesAndVectorsThatStillFit()
    {
        // every x solves 3 * B * x = value * B * x with the value 3
        var b = Matrix<double>.From([[5, 2, 1], [2, 4, 1], [1, 1, 3]]);

        var eigen = GeneralizedSymmetricEigen<double>.Factorize(3 * b, b);

        AssertClose([3, 3, 3], eigen.Values, 1e-14);
        AssertClose(Matrix<double>.Identity(3), eigen.Vectors.Transpose() * b * eigen.Vectors, 1e-14);
    }

    [Fact]
    public void Factorize_WhenTheUnitsChange_GivesTheSameValues()
    {
        // unknowns in millimetres, metres and kilometres in place of metres multiply row and column i by a factor
        double[] units = [1e-3, 1, 1e3];
        var a = Matrix<double>.From([[4, 1, -2], [1, -2, 0], [-2, 0, 3]]);
        var b = Matrix<double>.From([[5, 2, 1], [2, 4, 1], [1, 1, 3]]);

        var expected = GeneralizedSymmetricEigen<double>.Factorize(a, b);
        var actual = GeneralizedSymmetricEigen<double>.Factorize(InUnits(a), InUnits(b));

        AssertClose(expected.Values, actual.Values, 1e-14);

        Matrix<double> InUnits(Matrix<double> matrix) =>
            Matrix<double>.Create(3, 3, (i, j) => matrix[i, j] * units[i] * units[j]);
    }

    [Fact]
    public void Factorize_WhenBIsCloseToSingular_LosesOnlyTheDigitsItHasTo()
    {
        // the Hilbert matrix 1 / (i + j + 1). The largest value is 1 over its smallest eigenvalue, 1e-7, so rounding in
        // the entries of B costs 7 of the 16 digits. The expected ones come from mpmath, for the same doubles
        var b = Matrix<double>.Create(6, 6, (i, j) => 1.0 / (i + j + 1));

        var values = GeneralizedSymmetricEigen<double>.Factorize(Matrix<double>.Identity(6), b).Values;

        Assert.Equal(1, values[0] / 9235320.24471936099, 1e-9);
        Assert.Equal(1, values[1] / 79549.7033507417834, 1e-9);
        Assert.Equal(1, values[5] / 0.617703432665958376, 1e-9);
    }

    [Fact]
    public void Factorize_WhenAColumnOfBIsMadeOfOthers_Refuses()
    {
        // the third variable is the sum of the first two. Rounding hides that, and values up to 1e16 would come out
        var random = new Random(1);
        for (var trial = 0; trial < 200; trial++)
        {
            var data = Matrix<double>.Create(20, 3, (_, _) => random.NextDouble());
            for (var i = 0; i < 20; i++) data[i, 2] = data[i, 0] + data[i, 1];
            var b = data.Transpose() * data;

            Assert.Throws<CalculationException>(
                () => GeneralizedSymmetricEigen<double>.Factorize(Matrix<double>.Identity(3), b));
        }
    }

    [Fact]
    public void Factorize_WhenBIsSingularToWithinRounding_NamesTheColumn()
    {
        // 2e-14 is left of the second variance, and 20 rows round it by 4e-15. Cholesky accepts b, but the largest
        // eigenvalue has no certain digit
        var b = Matrix<double>.Identity(20);
        (b[0, 1], b[1, 0], b[1, 1]) = (1, 1, 1 + 2e-14);

        var error = Assert.Throws<CalculationException>(
            () => GeneralizedSymmetricEigen<double>.Factorize(Matrix<double>.Identity(20), b));
        Assert.Contains("column 0 is nearly a linear combination", error.Message);

        // with 1e-15 left, Cholesky refuses it
        b[1, 1] = 1 + 1e-15;
        error = Assert.Throws<CalculationException>(
            () => GeneralizedSymmetricEigen<double>.Factorize(Matrix<double>.Identity(20), b));
        Assert.Contains("a column that is a linear combination of the others", error.Message);
    }

    [Fact]
    public void Factorize_WhenBIsNotPositiveDefinite_SaysThatItIsB()
    {
        // [1, -1] * B * [1, -1] = -2
        var b = Matrix<double>.From([[1, 2], [2, 1]]);

        var error = Assert.Throws<CalculationException>(
            () => GeneralizedSymmetricEigen<double>.Factorize(Matrix<double>.Identity(2), b));

        Assert.Contains("b is not positive definite", error.Message);
    }

    [Fact]
    public void Factorize_WhenGivenFloats_KeepsTheirDigits()
    {
        var a = Matrix<float>.From([[6, -2], [-2, 2]]);
        var b = Matrix<float>.From([[2, 0], [0, 1]]);

        var values = GeneralizedSymmetricEigen<float>.Factorize(a, b).Values;

        Assert.Equal(4, values[0], 1e-6f);
        Assert.Equal(1, values[1], 1e-6f);
    }

    [Fact]
    public void Factorize_WhenThereAreNoRows_ReturnsNothing()
    {
        var nothing = new Matrix<double>(0, 0);

        Assert.Equal(0, GeneralizedSymmetricEigen<double>.Factorize(nothing, nothing).Values.Length);
    }

    [Fact]
    public void Factorize_WhenAnArgumentIsWrong_NamesIt()
    {
        var good = Matrix<double>.Identity(2);
        var lopsided = Matrix<double>.From([[2, 1], [0, 2]]);
        var missing = Matrix<double>.From([[2, double.NaN], [double.NaN, 2]]);

        AssertRefuses("a", lopsided, good);
        AssertRefuses("a", missing, good);
        AssertRefuses("a", new Matrix<double>(2, 3), good);
        AssertRefuses("b", good, lopsided);
        AssertRefuses("b", good, missing);
        AssertRefuses("b", good, Matrix<double>.Identity(3));

        static void AssertRefuses(string name, Matrix<double> a, Matrix<double> b) =>
            Assert.Throws<ArgumentException>(name, () => GeneralizedSymmetricEigen<double>.Factorize(a, b));
    }
}
