using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class LuOfComplexTests
{
    private static readonly Complex I = Complex.ImaginaryOne;

    [Fact]
    public void Solve_WhenGivenACircuit_FindsTheCurrents()
    {
        // two loops share a coil of i ohms. The first also has 5 volts and a resistor of 1 ohm. The second has another
        // resistor of 1 ohm, and a capacitor of -i ohms, which cancels the coil there
        // (1 + i) * x - i * y = 5
        //      -i * x +     y = 0    so y = i * x, and (1 + i + 1) * x = 5 gives x = 5 / (2 + i) = 2 - i
        var lu = Lu<Complex>.Factorize(Matrix<Complex>.From([[1 + I, -I], [-I, 1]]));

        AssertNear([2 - I, 1 + 2 * I], lu.Solve([5, 0]), 1e-15);
        Assert.Equal(0, (lu.Determinant - (2 + I)).Magnitude, 1e-15);
    }

    [Fact]
    public void Solve_WhenGivenTheIdentity_FindsTheInverse()
    {
        // [1, i; i, 1] * [1, -i; -i, 1] = [2, 0; 0, 2]
        var inverse = Lu<Complex>.Factorize(Matrix<Complex>.From([[1, I], [I, 1]])).Solve(Matrix<Complex>.Identity(2));

        AssertNear([0.5, -0.5 * I], inverse.Column(0), 1e-15);
        AssertNear([-0.5 * I, 0.5], inverse.Column(1), 1e-15);
    }

    [Fact]
    public void Solve_WhenPivotAndAnswerAreImaginary_LooksAtMoreThanTheirRealParts()
    {
        //         2y = 4i     so y = 2i
        // i * x +  y = 2i - 1 and i * x = -1, so x = i
        // the only pivot for x is i. One swap makes the determinant -(i * 2)
        var lu = Lu<Complex>.Factorize(Matrix<Complex>.From([[0, 2], [I, 1]]));

        AssertNear([I, 2 * I], lu.Solve([4 * I, 2 * I - 1]), 1e-15);
        Assert.Equal(-2 * I, lu.Determinant);
    }

    [Fact]
    public void Solve_WhenGivenRandomEquations_AgreesWithARealMatrixOfTwiceTheSize()
    {
        var random = new Random(1);
        for (var trial = 0; trial < 300; trial++)
        {
            var n = 1 + trial % 8;
            var a = Matrix<Complex>.Create(n, n, (_, _) => RandomNumber(random));
            var b = Vector<Complex>.Create(n, _ => RandomNumber(random));

            var x = Lu<Complex>.Factorize(a).Solve(b);

            var expected = Together(Lu<double>.Factorize(AsReal(a)).Solve(AsReal(b)));
            AssertNear(expected, x, 1e-12 * expected.Norm);
        }
    }

    [Fact]
    public void Factorize_WhenARowIsACombinationOfTheOthers_IsSingular()
    {
        var random = new Random(2);
        for (var trial = 0; trial < 300; trial++)
        {
            // the last row adds up complex multiples of the others, and only rounding stops it from being exact
            var n = 2 + trial % 5;
            var a = Matrix<Complex>.Create(n, n, (_, _) => RandomNumber(random));
            var multiples = Vector<Complex>.Create(n - 1, _ => RandomNumber(random));
            for (var j = 0; j < n; j++)
            {
                a[n - 1, j] = multiples.Dot(a.Column(j)[..^1]);
            }

            Assert.True(Lu<Complex>.Factorize(a).IsSingular);
        }
    }

    [Fact]
    public void Solve_WhenNotOneDigitIsCertain_Throws()
    {
        // as in LuTests, with the second equation and the second unknown multiplied by i, for k = 1000 and 1e7:
        // (k + 1) * x + k * y = 1 and k * x + (k - 1) * y = 2 have the answer x = k + 1 and y = -(k + 2)
        static Lu<Complex> Equations(double k) =>
            Lu<Complex>.Factorize(Matrix<Complex>.From([[k + 1, k * I], [k * I, 1 - k]]));

        AssertNear([1001, 1002 * I], Equations(1000).Solve([1, 2 * I]), 1e-6);
        Assert.Throws<CalculationException>(() => Equations(1e7).Solve([1, 2 * I]));
    }

    [Fact]
    public void Factorize_WhenNumbersHaveNoFractions_SaysWhichTypesDo()
    {
        var error = Assert.Throws<ArgumentException>("a", () => Lu<int>.Factorize(Matrix<int>.Identity(2)));
        Assert.Contains("double, float, Half or Complex, and not of Int32", error.Message);

        // these two have fractions, but not the rounding that the rest of Lu relies on
        Assert.Throws<ArgumentException>("a", () => Lu<decimal>.Factorize(Matrix<decimal>.Identity(2)));
        Assert.Throws<ArgumentException>("a", () => Lu<Dual>.Factorize(Matrix<Dual>.Identity(2)));
    }

    [Fact]
    public void Factorize_WhenAnImaginaryPartIsNotFinite_NamesItsPosition()
    {
        var a = Matrix<Complex>.From([[1, 2], [new Complex(3, double.NaN), 4]]);

        var error = Assert.Throws<ArgumentException>("a", () => Lu<Complex>.Factorize(a));

        Assert.Contains("(1, 0)", error.Message);
    }

    [Fact]
    public void SolveClosest_WhenAComplexMatrixIsWrittenAsARealOne_FindsTheClosestAnswer()
    {
        // the columns are at right angles, so each answer is a projection onto one of them
        // the first is (3i + 3 + 0) / 3 = 1 + i. The second takes the conjugates of i and -i, so (-i * 3 + i * 0) / 2
        var a = Matrix<Complex>.From([[1, 0], [1, I], [1, -I]]);
        var real = AsReal(a);

        var x = Together(Qr<double>.Factorize(real).SolveClosest(AsReal([3 * I, 3, 0])));

        AssertNear([1 + I, -1.5 * I], x, 1e-15);

        // the singular values are the lengths of those columns, and each is there twice
        var expected = new[] { 3.0, 3, 2, 2 }.Select(Math.Sqrt).ToArray();
        MatrixAssertions.AssertClose(expected, Svd<double>.Factorize(real).Values, 1e-15);
    }

    [Theory]
    [InlineData(5e13, false)]
    [InlineData(1.5e14, true)]
    public void Solve_WhenAnEquationIsMultipliedByI_RefusesTheSameOnes(double k, bool refuses)
    {
        // x = 1 and x - y / k = 1 - 1 / k give x = y = 1, but y is k times a small difference, so its error grows
        // with k. In the inverse, the row of y has the size k * [1, i], where i * i must not cancel the 1
        var real = Lu<double>.Factorize(Matrix<double>.From([[1, 0], [1, -1 / k]]));
        var complex = Lu<Complex>.Factorize(Matrix<Complex>.From([[1, 0], [I, -I / k]]));

        Assert.Equal(refuses, Record.Exception(() => real.Solve([1, 1 - 1 / k])) is CalculationException);
        Assert.Equal(refuses, Record.Exception(() => complex.Solve([1, I * (1 - 1 / k)])) is CalculationException);
    }

    // the recipe in ComingFrom.md: (B + i * C) * (x + i * y) = (B * x - C * y) + i * (C * x + B * y)
    // so the real matrix [B, -C; C, B] does the same to x and y, one above the other
    private static Matrix<double> AsReal(Matrix<Complex> a) =>
        Matrix<double>.Create(2 * a.Rows, 2 * a.Columns, (i, j) =>
        {
            var entry = a[i % a.Rows, j % a.Columns];
            return i < a.Rows == j < a.Columns ? entry.Real : i < a.Rows ? -entry.Imaginary : entry.Imaginary;
        });

    private static Vector<double> AsReal(Vector<Complex> b) =>
        Vector<double>.Create(2 * b.Length, i => i < b.Length ? b[i].Real : b[i - b.Length].Imaginary);

    private static Vector<Complex> Together(Vector<double> x) =>
        Vector<Complex>.Create(x.Length / 2, i => new Complex(x[i], x[i + x.Length / 2]));

    private static Complex RandomNumber(Random random) => new(random.NextDouble() - 0.5, random.NextDouble() - 0.5);

    private static void AssertNear(Vector<Complex> expected, Vector<Complex> actual, double tolerance) =>
        Assert.InRange((expected - actual).Norm, 0, tolerance);
}
