using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class VariableTests
{
    [Fact]
    public void Arithmetic_WhenWorkedByHand_GivesEachInputItsDerivative()
    {
        // at a = 6 and b = 2
        AssertGradient(8, [1, 1], p => p[0] + p[1]);
        AssertGradient(4, [1, -1], p => p[0] - p[1]);
        AssertGradient(12, [2, 6], p => p[0] * p[1]);   // b and a
        AssertGradient(3, [0.5, -1.5], p => p[0] / p[1]); // 1 / b and -a / b^2
        AssertGradient(-6, [-1, 0], p => -p[0]);
        AssertGradient(9, [1, 0], p => 1 + p[0] + 2);

        static void AssertGradient(double value, double[] gradient, Func<VariableVector, Variable> f)
        {
            var result = Gradient.ByReverseMode(f, [6, 2]);
            Assert.Equal(value, result.Value);
            Assert.Equal(gradient, result.Gradient.ToArray());
        }
    }

    [Fact]
    public void Arithmetic_WhenANumberIsUsedAgain_AddsUpWhatEachUseGives()
    {
        // x * x * x at 2 has the derivative 3 * x^2 = 12, which is 4 from each of its three uses
        Assert.Equal(12, Gradient.ByReverseMode(p => p[0] * p[0] * p[0], [2]).Gradient[0]);
    }

    [Theory]
    [InlineData(0.3)]
    [InlineData(1)]
    [InlineData(2.5)]
    public void Functions_MatchDualAndTheEstimatedDerivative(double at)
    {
        AssertSame(Variable.Exp, Dual.Exp, Math.Exp);
        AssertSame(Variable.Log, Dual.Log, Math.Log);
        AssertSame(Variable.Sqrt, Dual.Sqrt, Math.Sqrt);
        AssertSame(Variable.Sin, Dual.Sin, Math.Sin);
        AssertSame(Variable.Cos, Dual.Cos, Math.Cos);
        AssertSame(Variable.Tan, Dual.Tan, Math.Tan);
        AssertSame(Variable.Tanh, Dual.Tanh, Math.Tanh);
        AssertSame(x => Variable.Abs(-x), x => Dual.Abs(-x), x => Math.Abs(-x));
        AssertSame(x => Variable.Pow(x, 1.5), x => Dual.Pow(x, 1.5), x => Math.Pow(x, 1.5));

        void AssertSame(Func<Variable, Variable> f, Func<Dual, Dual> dual, Func<double, double> plain)
        {
            // 2 * f(3 * x), so that a missing chain rule shows on either side
            var (value, gradient) = Gradient.ByReverseMode(p => 2 * f(3 * p[0]), [at]);
            var expected = 2 * dual(3 * new Dual(at, 1));
            var estimate = Derivative.At(x => 2 * plain(3 * x), at, largestStep: 0.05);

            Assert.Equal(expected.Value, value, 1e-13 * Math.Abs(value));
            Assert.Equal(expected.Derivative, gradient[0], 1e-13 * Math.Abs(gradient[0]));
            Assert.Equal(estimate, gradient[0], 1e-7 * (1 + Math.Abs(estimate)));
        }
    }

    [Theory]
    [InlineData(3, 1, 3, 1, 0)]
    [InlineData(1, 3, 3, 0, 1)]
    [InlineData(2, 2, 2, 0.5, 0.5)] // halfway between them, as in Dual
    public void MaxAndMin_FollowTheOneThatIsTaken(double a, double b, double largest, double byA, double byB)
    {
        var max = Gradient.ByReverseMode(p => Variable.Max(p[0], p[1]), [a, b]);
        var min = Gradient.ByReverseMode(p => Variable.Min(p[0], p[1]), [-a, -b]);

        Assert.Equal((largest, byA, byB), (max.Value, max.Gradient[0], max.Gradient[1]));
        Assert.Equal((-largest, byA, byB), (min.Value, min.Gradient[0], min.Gradient[1]));
    }

    [Theory]
    [InlineData(double.NaN, 1)]
    [InlineData(1, double.NaN)]
    public void Max_WhenEitherIsNotANumber_IsNotANumber(double a, double b)
    {
        Assert.Equal(double.NaN, Gradient.ByReverseMode(p => Variable.Max(p[0], p[1]), [a, b]).Value);
    }

    [Theory]
    [InlineData(-2, 4, -4)]
    [InlineData(2, 8, 12)]
    public void Branch_WhenTaken_GivesTheDerivativeOfThatBranch(double at, double value, double derivative)
    {
        // x^2 below 0, and x^3 above
        var result = Gradient.ByReverseMode(p => p[0] < 0 ? p[0] * p[0] : p[0] * p[0] * p[0], [at]);

        Assert.Equal((value, derivative), (result.Value, result.Gradient[0]));
    }

    [Fact]
    public void Comparisons_LookAtTheValues()
    {
        Gradient.ByReverseMode(p =>
        {
            Assert.True(p[0] == p[1] && p[0] == 2 && p[0] != p[2] && p[0].Equals(p[1]));
            Assert.True(p[0] < p[2] && p[0] < 3 && p[2] > p[0] && p[2] > 2);
            Assert.True(p[0] <= 2 && p[0] >= 2 && !(p[0] < 2) && !(p[0] > 2) && !(p[0] >= 3));
            return p[0];
        }, [2, 2, 3]);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e100)]
    public void Arithmetic_WhenUnitsChange_ChangesOnlyTheUnits(double unit)
    {
        // a / b + a at (3, 4) has the derivatives 1 / 4 + 1 and -3 / 16. Here both are in units of their own
        var (_, gradient) = Gradient.ByReverseMode(p => p[0] / p[1] + p[0] / unit, [3 * unit, 4 * unit]);

        Assert.Equal(0.25, gradient[0] * unit - 1, 1e-14);
        Assert.Equal(-3 / 16.0, gradient[1] * unit, 1e-14);
    }
}
