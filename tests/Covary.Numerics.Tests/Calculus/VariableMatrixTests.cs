using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class VariableMatrixTests
{
    [Fact]
    public void Times_WhenARowMeetsAColumn_MatchesHandWorking()
    {
        // 10 * [a, b] * [c; d] = 10 * (a * c + b * d), at (1, 2, 3, 4)
        var (value, gradient) = Gradient.ByReverseMode(
            p => 10 * (p[..2].ToMatrix(1, 2) * p[2..].ToMatrix(2, 1)).Sum(), [1, 2, 3, 4]);

        Assert.Equal(110, value);
        Assert.Equal([30, 40, 10, 20], gradient.ToArray());
    }

    [Fact]
    public void Times_WhenAVectorIsOnTheRight_MatchesHandWorking()
    {
        // y = A * v with A = [1, 2; 3, 4] and v = (5, 6). In y_0 + 10 * y_1, row i of A gets v times 1 or 10
        Vector<double> weights = [1, 10];

        var (value, gradient) = Gradient.ByReverseMode(
            p => (p[..4].ToMatrix(2, 2) * p[4..]).Dot(weights), [1, 2, 3, 4, 5, 6]);

        Assert.Equal(17 + 390, value);
        Assert.Equal([5, 6, 50, 60, 31, 42], gradient.ToArray());
    }

    [Fact]
    public void Trace_WhenAMatrixMeetsItself_GivesTwiceItsTranspose()
    {
        // the trace of A * A is a^2 + 2 * b * c + d^2
        var (value, gradient) = Gradient.ByReverseMode(p =>
        {
            var a = p.ToMatrix(2, 2);
            return (a * a).Trace();
        }, [1, 2, 3, 4]);

        Assert.Equal(1 + 12 + 16, value);
        Assert.Equal([2, 6, 4, 8], gradient.ToArray());
    }

    [Fact]
    public void Operations_MatchDualNumbersAndEstimates()
    {
        var c = Matrix<double>.From([[0.5, -2, 3], [1, 0.25, -1]]);
        var dualC = Matrix<Dual>.Create(2, 3, (i, j) => c[i, j]);

        // each uses A in more than one place, and the second function is the same with Dual
        AssertMatches(a => a + a.Map(Dual.Exp), a => a + Each(a, (x, _, _) => Dual.Exp(x)));
        AssertMatches(a => a - c, a => a - dualC);
        AssertMatches(a => c - a, a => dualC - a);
        AssertMatches(a => a.PointwiseMultiply(a + c), a => a.PointwiseMultiply(a + dualC));
        AssertMatches(a => a * a.Transpose(), a => a * a.Transpose());
        AssertMatches(a => c * a.Transpose(), a => dualC * a.Transpose());
        AssertMatches(a => a.Transpose() * c, a => a.Transpose() * dualC);
        AssertMatches(a => a.Sum() * a, a => Sum(a) * a);
        AssertMatches(a => a.AddToDiagonal(a.Sum()), a => Each(a, (x, i, j) => i == j ? x + Sum(a) : x));
        AssertMatches(a => a * a.Diagonal()[1], a => a * a[1, 1]);
        AssertMatches(a => -a, a => -1 * a);
        AssertMatches(a => a / a.Sum(), a => Each(a, (x, _, _) => x / Sum(a)));
        AssertMatches(a => a.Sum() * c + c * a.Diagonal()[1], a => (Sum(a) + a[1, 1]) * dualC);
        AssertMatches(a => c / a.Sum(), a => 1 / Sum(a) * dualC);
        AssertMatches(a => (a * a.Transpose()).Trace() * a, a => (a * a.Transpose()).Trace() * a);
        AssertMatches(a => a.At([1, 0, 1]), a => Matrix<Dual>.Create(3, 3, (i, j) => a[(i + 1) % 2, j]));
        AssertMatches(
            a =>
            {
                var sums = a.ColumnSums();
                return VariableMatrix.FromColumns(sums, Vector<double>.From([1, 2, 3]), sums);
            },
            a => Matrix<Dual>.Create(3, 3, (i, j) => j == 1 ? i + 1 : a[0, i] + a[1, i]));
        AssertMatches(a => a.AddToRows(a.ColumnSums()), a => Each(a, (x, _, j) => x + a[0, j] + a[1, j]));

        static Matrix<Dual> Each(Matrix<Dual> a, Func<Dual, int, int, Dual> f) =>
            Matrix<Dual>.Create(a.Rows, a.Columns, (i, j) => f(a[i, j], i, j));

        static Dual Sum(Matrix<Dual> a) =>
            Enumerable.Range(0, a.Rows).Aggregate(new Dual(0, 0), (sum, i) => sum + a.Row(i).ToArray().Aggregate(
                new Dual(0, 0), (rowSum, x) => rowSum + x));
    }

    [Fact]
    public void CreateSymmetric_WhenAnEntryUsesTwoSettings_MatchesHandWorking()
    {
        // [s, s * t; s * t, s] adds up to 2 * s + 2 * s * t. At (3, 4) that is 30, and changes by 2 + 2 * 4 and 2 * 3
        var (value, gradient) = Gradient.ByReverseMode(
            p => VariableMatrix.CreateSymmetric(2, p, (s, i, j) => i == j ? s[0] : s[0] * s[1]).Sum(), [3, 4]);

        Assert.Equal(30, value);
        Assert.Equal([10, 6], gradient.ToArray());
    }

    [Fact]
    public void CreateSymmetric_WhenThereAreNoSettings_StillHasItsValues()
    {
        var (value, gradient) = Gradient.ByReverseMode(
            p => p[0] * VariableMatrix.CreateSymmetric(2, p[..0], (_, i, j) => i == j ? 5 : 1).Sum(), [2]);

        Assert.Equal(24, value);
        Assert.Equal([12], gradient.ToArray());
    }

    [Fact]
    public void SquaredDistances_WhenAPointMovesAway_MatchHandWorking()
    {
        // from (1, 2) to (4, 6) with weights of 1 and 2 it is 1 * 3^2 + 2 * 4^2 = 41
        // to move the first point by 1 along each input changes that by 2 * 1 * (1 - 4) and 2 * 2 * (2 - 6)
        var (value, gradient) = Gradient.ByReverseMode(p => VariableMatrix.SquaredDistances(
            p[..2].ToMatrix(1, 2), p[2..4].ToMatrix(1, 2), p[4..]).Sum(), [1, 2, 4, 6, 1, 2]);

        Assert.Equal(41, value);
        Assert.Equal([-6, -16, 6, 16, 9, 16], gradient.ToArray());

        // a weight of 0 hides its column, but more of it would still add 3^2
        var hidden = Gradient.ByReverseMode(weights => VariableMatrix.SquaredDistances(
            Matrix<double>.From([[1, 2]]), Matrix<double>.From([[4, 2]]), weights).Sum(), [0, 1]);
        Assert.Equal([9, 0], hidden.Gradient.ToArray());
    }

    [Fact]
    public void SquaredDistances_WhenPointsAreFarFromZeroAndClose_KeepTheirDigits()
    {
        // |a|^2 + |b|^2 - 2 * a . b has terms of 1e18 here, and a double rounds those to a multiple of 128
        var (value, gradient) = Gradient.ByReverseMode(p => VariableMatrix.SquaredDistances(
            p[..1].ToMatrix(1, 1), p[1..].ToMatrix(1, 1), Vector<double>.From([1])).Sum(), [1e9, 1e9 + 1]);

        Assert.Equal(1, value);
        Assert.Equal([-2, 2], gradient.ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(5)]
    public void SquaredDistances_WhenPointsAreTheSame_AllowARootOfThem(int twiceTheSmoothness)
    {
        // Matern kernels of a set of points with itself, so that the diagonal is 0. Weighed so that every entry counts
        Dual Matern(Dual square)
        {
            var q = Dual.Sqrt(twiceTheSmoothness * square);
            return (twiceTheSmoothness switch { 1 => 1, 3 => 1 + q, _ => 1 + q + q * q / 3 }) * Dual.Exp(-q);
        }

        double[] point = [0.3, 1.1, -0.4, 0.9, 0.2, 0.8, 1.5, 0.7];
        var weighing = Matrix<double>.Create(3, 3, (i, j) => 1 + i + 0.3 * j);
        var (_, gradient) = Gradient.ByReverseMode(p =>
        {
            var points = p[..6].ToMatrix(3, 2);
            var covariance = VariableMatrix.SquaredDistances(points, points, p[6..]).Map(Matern);
            return covariance.PointwiseMultiply(weighing).Sum();
        }, point);

        for (var k = 0; k < point.Length; k++)
        {
            var estimate = Derivative.At(moved =>
            {
                double At(int index) => index == k ? moved : point[index];
                var sum = 0.0;
                for (var i = 0; i < 3; i++)
                {
                    for (var j = 0; j < 3; j++)
                    {
                        var (first, second) = (At(2 * i) - At(2 * j), At(2 * i + 1) - At(2 * j + 1));
                        sum += weighing[i, j] * Matern(At(6) * first * first + At(7) * second * second).Value;
                    }
                }

                return sum;
            }, point[k], largestStep: 0.05);
            Assert.Equal(estimate, gradient[k], 1e-8);
        }
    }

    [Fact]
    public void ByReverseMode_WhenANetworkIsTrained_MatchesTheGradientByHand()
    {
        // 3 inputs, 4 hidden units and 1 output, so 12 + 4 + 4 + 1 weights
        var random = new Random(1);
        var x = Matrix<double>.Create(20, 3, (_, _) => 2 * random.NextDouble() - 1);
        var y = Vector<double>.Create(20, _ => random.NextDouble());
        var p = Vector<double>.Create(21, _ => random.NextDouble() - 0.5);
        VariableMatrix inputs = x;

        var (value, gradient) = Gradient.ByReverseMode(weights =>
        {
            var hidden = (inputs * weights[..12].ToMatrix(3, 4)).AddToRows(weights[12..16]).Map(Dual.Tanh);
            var errors = hidden * weights[16..20] + weights[20] - y;
            return errors.Dot(errors);
        }, p);

        var expected = new Vector<double>(21);
        var loss = 0.0;
        for (var i = 0; i < x.Rows; i++)
        {
            var hidden = Vector<double>.Create(
                4, k => Math.Tanh(p[12 + k] + x[i, 0] * p[k] + x[i, 1] * p[4 + k] + x[i, 2] * p[8 + k]));
            var error = hidden.Dot(p[16..20]) + p[20] - y[i];
            loss += error * error;

            // back through the output, and then through each hidden unit, where tanh has the derivative 1 - tanh^2
            expected[20] += 2 * error;
            for (var k = 0; k < 4; k++)
            {
                var back = 2 * error * p[16 + k] * (1 - hidden[k] * hidden[k]);
                expected[16 + k] += 2 * error * hidden[k];
                expected[12 + k] += back;
                for (var j = 0; j < 3; j++) expected[4 * j + k] += back * x[i, j];
            }
        }

        Assert.Equal(loss, value, 1e-13);
        for (var k = 0; k < p.Length; k++) Assert.Equal(expected[k], gradient[k], 1e-13);
    }

    [Fact]
    public void Conversion_WhenTheMatrixChangesBeforeTheWayBack_KeepsTheOldValues()
    {
        var (_, gradient) = Gradient.ByReverseMode(p =>
        {
            var x = Matrix<double>.From([[1, 2]]);
            var product = x * p.ToMatrix(2, 1);
            x[0, 0] = 100;
            return product.Sum();
        }, [1, 1]);

        Assert.Equal([1, 2], gradient.ToArray());
    }

    [Fact]
    public void Operations_WhenSizesDiffer_Throw()
    {
        Matrix<double> wide = new(2, 3);

        AssertThrows(p => p.ToMatrix(2, 2).Sum(), "2 by 2 does not fit a vector with 6 values");
        AssertThrows(p => p.ToLowerTriangle(2).Sum(), "A lower triangle of 2 by 2 has 3 entries, but the vector has 6");
        AssertThrows(p => (p.ToMatrix(3, 2) + wide).Sum(), "same size");
        AssertThrows(
            p => VariableMatrix.SquaredDistances(p.ToMatrix(3, 2), wide, p[..2]).Sum(), "have 2 and 3 columns");
        AssertThrows(p => (p.ToMatrix(2, 3) * wide).Sum(), "must have 3 rows");
        AssertThrows(p => p.ToMatrix(3, 2).AddToRows(p).Sum(), "Expected 2 values, one for each column");
        Assert.Throws<InvalidOperationException>(
            () => Gradient.ByReverseMode(p => p.ToMatrix(2, 3).Trace(), new double[6]));

        static void AssertThrows(Func<VariableVector, Variable> f, string message) =>
            Assert.Contains(message, Assert.Throws<ArgumentException>(
                () => Gradient.ByReverseMode(f, new double[6])).Message);
    }

    [Fact]
    public void AddToRows_WhenTheRowIsFromAnotherCall_Throws()
    {
        var error = Assert.Throws<InvalidOperationException>(() => Gradient.ByReverseMode(
            outer => Gradient.ByReverseMode(inner => inner.ToMatrix(1, 1).AddToRows(outer).Sum(), [1]).Value, [1]));

        Assert.Contains("two calls", error.Message);
    }

    /// <summary>
    /// Weighs the entries of f(A), for A with 2 rows of 3, so that a derivative in the wrong place shows.
    /// </summary>
    private static void AssertMatches(
        Func<VariableMatrix, VariableMatrix> f, Func<Matrix<Dual>, Matrix<Dual>> withDual)
    {
        double[] point = [0.7, 1.3, -0.4, 0.2, -0.9, 0.5];

        var (value, gradient) = Gradient.ByReverseMode(p =>
        {
            var result = f(p.ToMatrix(2, 3));
            return result.PointwiseMultiply(
                Matrix<double>.Create(result.Rows, result.Columns, Weight)).Sum();
        }, point);

        Dual Weighted(Vector<Dual> p)
        {
            var result = withDual(Matrix<Dual>.Create(2, 3, (i, j) => p[3 * i + j]));
            var sum = new Dual(0, 0);
            for (var i = 0; i < result.Rows; i++)
            {
                for (var j = 0; j < result.Columns; j++) sum += Weight(i, j) * result[i, j];
            }

            return sum;
        }

        var expected = Gradient.At(Weighted, point);
        Assert.Equal(expected.Value, value, 1e-12);
        for (var k = 0; k < point.Length; k++)
        {
            Assert.Equal(expected.Gradient[k], gradient[k], 1e-12);

            var estimate = Derivative.At(x =>
                Weighted(Vector<Dual>.Create(6, i => i == k ? x : point[i])).Value, point[k], largestStep: 0.2);
            Assert.Equal(estimate, gradient[k], 1e-8 * (1 + Math.Abs(estimate)));
        }

        static double Weight(int i, int j) => 1 + 3 * i + 0.7 * j * j;
    }
}
