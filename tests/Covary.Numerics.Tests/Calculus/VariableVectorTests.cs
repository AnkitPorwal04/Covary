using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class VariableVectorTests
{
    [Fact]
    public void Times_WhenAMatrixIsOnTheLeft_MatchesHandWorking()
    {
        // for y = A * v, the sum of y_0 + 10 * y_1 has the gradient A^T * (1, 10) = (1 + 30, 2 + 40)
        var a = Matrix<double>.From([[1, 2], [3, 4]]);
        Vector<double> weights = [1, 10];

        var (value, gradient) = Gradient.ByReverseMode(v => (a * v).Dot(weights), [1, 1]);

        Assert.Equal(73, value);
        Assert.Equal([31, 42], gradient.ToArray());
    }

    [Fact]
    public void Dot_WhenAVectorMeetsItself_GivesTwiceTheVector()
    {
        var (value, gradient) = Gradient.ByReverseMode(v => v.Dot(v), [3, 4]);

        Assert.Equal(25, value);
        Assert.Equal([6, 8], gradient.ToArray());
    }

    [Fact]
    public void Operations_MatchEstimatesFromTheirValues()
    {
        var c = Vector<double>.From([0.5, -2, 3]);
        var a = Matrix<double>.From([[1, 2, 3], [-1, 0.5, 2]]);

        // each depends on p in more than one place, and v(p) is what a plain vector would give
        AssertMatches(p => p + p * 2, v => v + v * 2);
        AssertMatches(p => p - c, v => v - c);
        AssertMatches(p => c - p, v => c - v);
        AssertMatches(p => -p, v => -v);
        AssertMatches(p => p.PointwiseMultiply(p + c), v => v.PointwiseMultiply(v + c));
        AssertMatches(p => a * p, v => a * v);

        AssertMatches(p => p[1] + p, v => Each(v, x => v[1] + x));
        AssertMatches(p => p + p[1], v => Each(v, x => x + v[1]));
        AssertMatches(p => p[1] - p, v => Each(v, x => v[1] - x));
        AssertMatches(p => p - p[1], v => Each(v, x => x - v[1]));
        AssertMatches(p => p[1] * p, v => v[1] * v);
        AssertMatches(p => p * p[1], v => v[1] * v);
        AssertMatches(p => p / p[1], v => v / v[1]);

        // the same with a vector of constants
        AssertMatches(p => p[1] + c, v => Each(c, x => v[1] + x));
        AssertMatches(p => c + p[1], v => Each(c, x => x + v[1]));
        AssertMatches(p => p[1] - c, v => Each(c, x => v[1] - x));
        AssertMatches(p => c - p[1], v => Each(c, x => x - v[1]));
        AssertMatches(p => p[1] * c, v => v[1] * c);
        AssertMatches(p => c * p[1], v => v[1] * c);
        AssertMatches(p => c / p[1], v => c / v[1]);

        AssertMatches(p => p[1..] + p[..2], v => v[1..] + v[..2]);
        AssertMatches(p => p.At([2, 0, 2]), v => [v[2], v[0], v[2]]);
        AssertMatches(p => p.Sum() * p, v => (v[0] + v[1] + v[2]) * v);
        AssertMatches(p => p.Map(Dual.Exp), v => Each(v, Math.Exp));
        AssertMatches(p => p.Map((x, i) => Dual.Pow(x, i)), v => [1, v[1], v[2] * v[2]]);

        static Vector<double> Each(Vector<double> v, Func<double, double> f) =>
            Vector<double>.Create(v.Length, i => f(v[i]));
    }

    [Fact]
    public void At_WhenAPositionIsOutside_NamesIt()
    {
        var error = Assert.Throws<IndexOutOfRangeException>(() =>
            Gradient.ByReverseMode(p => p.At([0, 3]).Sum(), [1, 2]));

        Assert.Contains("Index 3", error.Message);
    }

    [Fact]
    public void Operations_WhenLengthsDiffer_Throw()
    {
        Assert.Throws<ArgumentException>(() => Gradient.ByReverseMode(p => (p + p[1..]).Sum(), [1, 2]));
        Assert.Throws<ArgumentException>(() => Gradient.ByReverseMode(p => p.Dot(p[1..]), [1, 2]));
        Assert.Throws<ArgumentException>(() =>
            Gradient.ByReverseMode(p => (new Matrix<double>(2, 3) * p).Sum(), [1, 2]));
    }

    /// <summary>Weighs the entries by 1, 10 and 100, so that a derivative in the wrong place shows.</summary>
    private static void AssertMatches(
        Func<VariableVector, VariableVector> f, Func<Vector<double>, Vector<double>> plain)
    {
        double[] point = [0.7, 1.3, -0.4];
        static Vector<double> Weights(int length) => Vector<double>.Create(length, i => Math.Pow(10, i));

        var (value, gradient) = Gradient.ByReverseMode(p =>
        {
            var result = f(p);
            return result.Dot(Weights(result.Length));
        }, point);

        double Weighted(Vector<double> v) => plain(v).Dot(Weights(plain(v).Length));
        Assert.Equal(Weighted(Vector<double>.From(point)), value, 1e-12);
        for (var i = 0; i < point.Length; i++)
        {
            var estimate = Derivative.At(x =>
            {
                var moved = Vector<double>.From(point);
                moved[i] = x;
                return Weighted(moved);
            }, point[i], largestStep: 0.2);
            Assert.Equal(estimate, gradient[i], 1e-8 * (1 + Math.Abs(estimate)));
        }
    }
}
