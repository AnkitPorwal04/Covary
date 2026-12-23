using System.Globalization;
using System.Numerics;
using Covary.Numerics.Calculus;

namespace Covary.Numerics.Tests.Calculus;

public class DualTests
{
    [Fact]
    public void Arithmetic_WhenWorkedByHand_CarriesTheDerivative()
    {
        // f = x^2 * (x + 1) / 2 at 3. The parts are x^2 = 9 with derivative 6, and x + 1 = 4 with derivative 1
        // their product is 36 with derivative 6 * 4 + 9 * 1 = 33, and half of that is 18 with derivative 16.5
        var x = new Dual(3, 1);

        AssertDual(9, 6, x * x);
        AssertDual(4, 1, x + 1);
        AssertDual(18, 16.5, x * x * (x + 1) / 2);
    }

    [Fact]
    public void Arithmetic_WhenBothSidesChange_MatchesHandWorking()
    {
        var a = new Dual(6, 1);
        var b = new Dual(2, 3);

        AssertDual(8, 4, a + b);
        AssertDual(4, -2, a - b);
        AssertDual(-6, -1, -a);

        // 1 * 2 + 6 * 3 = 20
        AssertDual(12, 20, a * b);

        // (a' * b - a * b') / b^2 = (1 * 2 - 6 * 3) / 4 = -4
        AssertDual(3, -4, a / b);
    }

    [Theory]
    [InlineData(0.3)]
    [InlineData(1)]
    [InlineData(2.5)]
    public void Functions_WhenXIsPositive_MatchTheKnownDerivatives(double at)
    {
        // a derivative of 2 instead of 1, so that a missing chain rule shows
        var x = new Dual(at, 2);

        AssertClose(Math.Sqrt(at), 1 / (2 * Math.Sqrt(at)) * 2, Dual.Sqrt(x));
        AssertClose(Math.Exp(at), Math.Exp(at) * 2, Dual.Exp(x));
        AssertClose(Math.Log(at), 1 / at * 2, Dual.Log(x));
        AssertClose(Math.Sin(at), Math.Cos(at) * 2, Dual.Sin(x));
        AssertClose(Math.Cos(at), -Math.Sin(at) * 2, Dual.Cos(x));
        AssertClose(Math.Tan(at), 1 / (Math.Cos(at) * Math.Cos(at)) * 2, Dual.Tan(x));
        AssertClose(Math.Tanh(at), (1 - Math.Tanh(at) * Math.Tanh(at)) * 2, Dual.Tanh(x));
        AssertClose(Math.Pow(at, 1.5), 1.5 * Math.Sqrt(at) * 2, Dual.Pow(x, 1.5));
        AssertClose(Math.Pow(2, at), Math.Pow(2, at) * Math.Log(2) * 2, Dual.Pow(2, x));

        // x^x = exp(x * log(x)), with derivative x^x * (log(x) + 1)
        AssertClose(Math.Pow(at, at), Math.Pow(at, at) * (Math.Log(at) + 1) * 2, Dual.Pow(x, x));
    }

    [Fact]
    public void Tanh_WhenXIsLarge_StaysFinite()
    {
        // tanh = (e^x - e^-x) / (e^x + e^-x) would be infinity / infinity at 800. The derivative is near 4 * e^-2x
        AssertDual(1, 0, Dual.Tanh(new Dual(800, 1)));
        AssertDual(-1, 0, Dual.Tanh(new Dual(-800, 1)));
        Assert.Equal(1, Dual.Tanh(new Dual(20, 1)).Derivative / (4 * Math.Exp(-40)), 1e-12);
    }

    [Fact]
    public void Functions_WhenCombined_AgreeWithTheEstimatedDerivative()
    {
        var derivative = Dual.Exp(Dual.Sin(new Dual(0.7, 1)) / Dual.Log(new Dual(0.7, 1) + 2)).Derivative;
        var estimate = Derivative.At(x => Math.Exp(Math.Sin(x) / Math.Log(x + 2)), 0.7, largestStep: 1);

        // the estimate is the less exact of the two, with about 10 digits
        Assert.Equal(estimate, derivative, 1e-9);
    }

    [Fact]
    public void Functions_WhenWrittenByTheCaller_FollowTheSameRule()
    {
        static Dual Atan(Dual x) => new(Math.Atan(x.Value), x.Derivative / (1 + x.Value * x.Value));

        // the arctangent undoes the tangent, so together they are x, with derivative 1
        AssertClose(0.7, 1, Atan(Dual.Tan(new Dual(0.7, 1))));
    }

    [Fact]
    public void Loop_WhenItSettlesOnASquareRoot_AlsoSettlesOnItsDerivative()
    {
        // averaging a guess with x / guess homes in on root(x). At 9 that is 3, with derivative 1 / (2 * 3)
        var x = new Dual(9, 1);
        Dual guess = 1;

        for (var i = 0; i < 10; i++)
        {
            guess = (guess + x / guess) / 2;
        }

        AssertClose(3, 1.0 / 6, guess);
    }

    [Theory]
    [InlineData(-2, 4, -4)]
    [InlineData(2, 8, 12)]
    public void Branch_WhenTaken_GivesTheDerivativeOfThatBranch(double at, double value, double derivative)
    {
        static Dual SquareThenCube(Dual x) => x < 0 ? x * x : x * x * x;

        AssertDual(value, derivative, SquareThenCube(new Dual(at, 1)));
    }

    [Fact]
    public void Branch_WhenItReturnsAConstantAtOnePoint_HasNoDerivativeThere()
    {
        static Dual Square(Dual x) => x == 1 ? 1 : x * x;

        AssertDual(1, 0, Square(new Dual(1, 1)));
        AssertDual(4, 4, Square(new Dual(2, 1)));
    }

    [Theory]
    [InlineData(-3, 3, -1)]
    [InlineData(0, 0, 0)]
    [InlineData(3, 3, 1)]
    public void Abs_AroundItsCorner_GivesTheDerivativeOfEachSideAndHalfwayBetween(
        double at, double value, double derivative)
    {
        var x = new Dual(at, 1);

        AssertDual(value, derivative, Dual.Abs(x));

        // |x| is also the larger of x and -x, and root(x^2)
        AssertDual(value, derivative, Dual.Max(x, -x));
        AssertDual(value, derivative, Dual.Sqrt(x * x));
    }

    [Fact]
    public void MaxAndMin_WhenOneIsLarger_KeepTheDerivativeOfTheChosenOne()
    {
        var low = new Dual(1, 5);
        var high = new Dual(2, 7);

        AssertDual(2, 7, Dual.Max(low, high));
        AssertDual(2, 7, Dual.Max(high, low));
        AssertDual(1, 5, Dual.Min(low, high));
        AssertDual(1, 5, Dual.Min(high, low));
    }

    [Fact]
    public void MaxAndMin_WhenBothAreEqual_GoHalfwayBetweenTheDerivatives()
    {
        // x and x^2 cross at 1, where their derivatives are 1 and 2
        var x = new Dual(1, 1);

        AssertDual(1, 1.5, Dual.Max(x, x * x));
        AssertDual(1, 1.5, Dual.Min(x, x * x));
    }

    [Fact]
    public void MaxAndMin_WhenOneIsNaN_ReturnNaNLikeMath()
    {
        Assert.Equal(double.NaN, Dual.Max(double.NaN, 1).Value);
        Assert.Equal(double.NaN, Dual.Max(1, double.NaN).Value);
        Assert.Equal(double.NaN, Dual.Min(1, double.NaN).Value);
    }

    [Fact]
    public void Sqrt_WhenXIsZero_IsInfinitelySteepUnlessXIsConstant()
    {
        AssertDual(0, double.PositiveInfinity, Dual.Sqrt(new Dual(0, 1)));
        AssertDual(0, 0, Dual.Sqrt(0));
    }

    [Fact]
    public void SqrtAndLog_WhenXIsNegativeZero_KeepTheDirectionOfTheDerivative()
    {
        // -x is -0.0 here. root(-x) falls to 0 as x rises to 0, and log(-x) falls without limit
        var x = new Dual(0, 1);

        AssertDual(0, double.NegativeInfinity, Dual.Sqrt(-x));
        AssertDual(double.NegativeInfinity, double.NegativeInfinity, Dual.Log(-x));
    }

    [Fact]
    public void Derivative_WhenAStepOnTheWayIsInfinite_IsNotTheTrueDerivative()
    {
        // known limits. The cube root of x^3 is x, with derivative 1, but x^3 is level at 0 and looks like a constant
        var x = new Dual(0, 1);
        AssertDual(0, 0, Dual.Pow(x * x * x, 1.0 / 3));

        // x * root(x) has derivative 1.5 * root(x) = 0, and e^800 is too large for a double
        AssertDual(0, double.NaN, x * Dual.Sqrt(x));
        AssertDual(0, double.NaN, 1 / (1 + Dual.Exp(new Dual(800, 1))));
    }

    [Theory]
    [InlineData(-3, 2, 9, -6)]
    [InlineData(-2, 3, -8, 12)]
    [InlineData(-2, -1, -0.5, -0.25)]
    [InlineData(0, 0, 1, 0)]
    [InlineData(0, 1, 0, 1)]
    [InlineData(0, 2, 0, 0)]
    [InlineData(0, 0.5, 0, double.PositiveInfinity)]
    public void Pow_WhenBaseIsZeroOrNegative_MatchesHandWorking(double x, double power, double value, double derivative)
    {
        // the derivative is power * x^(power - 1), such as 2 * -3 = -6
        AssertDual(value, derivative, Dual.Pow(new Dual(x, 1), power));
    }

    [Fact]
    public void Pow_WhenOnlyThePowerChanges_NeedsAPositiveBase()
    {
        // 0^p is 0 for every p above 0, so it is flat
        AssertDual(0, 0, Dual.Pow(0, new Dual(2, 1)));

        // (-2)^p has a value at 2, but none at 2.1
        AssertDual(4, double.NaN, Dual.Pow(-2, new Dual(2, 1)));
    }

    [Fact]
    public void Functions_WhenThereIsNoValue_ReturnTheSameAsMath()
    {
        Assert.Equal(double.NaN, Dual.Log(new Dual(-1, 1)).Value);
        Assert.Equal(double.NaN, Dual.Sqrt(new Dual(-1, 1)).Value);
        Assert.Equal(double.NaN, Dual.Abs(new Dual(double.NaN, 1)).Value);
        Assert.Equal(double.NegativeInfinity, Dual.Log(new Dual(0, 1)).Value);
        Assert.Equal(double.PositiveInfinity, (1 / new Dual(0, 1)).Value);
    }

    [Fact]
    public void Comparison_WhenOnlyTheSlopesDiffer_TreatsThemAsEqual()
    {
        var still = new Dual(2, 0);
        var moving = new Dual(2, 1);

        Assert.True(still == moving && still <= moving && still >= moving && still.Equals(moving));
        Assert.False(still != moving || still < moving || still > moving);
        Assert.Equal(still.GetHashCode(), moving.GetHashCode());

        Assert.True(moving < 3 && moving <= 3 && moving != 3);
        Assert.True(moving > 1 && moving >= 1);
    }

    [Fact]
    public void Comparison_WhenValueIsNaN_FollowsDouble()
    {
        Dual nan = double.NaN;

        Assert.False(nan == double.NaN || nan < 1 || nan >= 1);
        Assert.True(nan != double.NaN);
        Assert.True(nan.Equals(double.NaN));
    }

    [Fact]
    public void Default_IsTheConstantZero()
    {
        // new vectors and matrices are filled with default values
        AssertDual(0, 0, default);
    }

    [Fact]
    public void ToString_ShowsTheValueAndTheDerivative()
    {
        Assert.Equal("9 (derivative 6)", new Dual(9, 6).ToString());
        Assert.Equal(
            "0.33 (derivative 2.00)",
            string.Create(CultureInfo.InvariantCulture, $"{new Dual(1.0 / 3, 2):F2}"));
    }

    [Fact]
    public void GenericCode_WhenItMakesANumber_GetsAConstant()
    {
        AssertDual(2, 0, Create<Dual, int>(2));
        AssertDual(2, 0, CreateSaturating<Dual, int>(2));
        AssertDual(2, 0, CreateTruncating<Dual, int>(2));
        AssertDual(0.5, 0, Parse<Dual>("0.5"));

        Assert.True(TryParse<Dual>("0.5", out var half));
        AssertDual(0.5, 0, half);
        Assert.False(TryParse<Dual>("a half", out _));

        static T Create<T, TFrom>(TFrom value) where T : INumberBase<T> where TFrom : INumberBase<TFrom> =>
            T.CreateChecked(value);

        static T CreateSaturating<T, TFrom>(TFrom value) where T : INumberBase<T> where TFrom : INumberBase<TFrom> =>
            T.CreateSaturating(value);

        static T CreateTruncating<T, TFrom>(TFrom value) where T : INumberBase<T> where TFrom : INumberBase<TFrom> =>
            T.CreateTruncating(value);

        static T Parse<T>(string text) where T : INumberBase<T> => T.Parse(text, CultureInfo.InvariantCulture);

        static bool TryParse<T>(string text, out T? result) where T : INumberBase<T> =>
            T.TryParse(text, CultureInfo.InvariantCulture, out result);
    }

    [Fact]
    public void GenericCode_WhenItAsksAboutANumber_GetsTheSameAnswersAsForADouble()
    {
        double[] numbers =
        [
            0, -0.0, 1, -1, 2, 0.5, double.Epsilon, double.NaN, double.PositiveInfinity, double.NegativeInfinity
        ];

        foreach (var a in numbers)
        {
            foreach (var b in numbers)
            {
                var expected = Ask(a, b);
                var actual = Ask<Dual>(a, b);

                Assert.Equal(expected.Answers, actual.Answers);
                Assert.Equal(expected.Results, actual.Results.Select(x => x.Value));
            }
        }

        static (bool[] Answers, T[] Results) Ask<T>(T a, T b) where T : INumberBase<T>
        {
            var (up, down) = (a, a);
            up++;
            down--;

            return (
                [
                    T.IsCanonical(a), T.IsComplexNumber(a), T.IsEvenInteger(a), T.IsFinite(a), T.IsImaginaryNumber(a),
                    T.IsInfinity(a), T.IsInteger(a), T.IsNaN(a), T.IsNegative(a), T.IsNegativeInfinity(a),
                    T.IsNormal(a), T.IsOddInteger(a), T.IsPositive(a), T.IsPositiveInfinity(a), T.IsRealNumber(a),
                    T.IsSubnormal(a), T.IsZero(a)
                ],
                [
                    T.Zero, T.One, T.AdditiveIdentity, T.MultiplicativeIdentity, up, down, +a,
                    T.MaxMagnitude(a, b), T.MaxMagnitudeNumber(a, b), T.MinMagnitude(a, b), T.MinMagnitudeNumber(a, b)
                ]);
        }
    }

    [Fact]
    public void CreateChecked_WhenItWouldLoseTheDerivative_ThrowsNotSupportedException()
    {
        Assert.Throws<NotSupportedException>(() => double.CreateChecked(new Dual(9, 6)));
    }

    [Fact]
    public void MaxMagnitude_WhenSignsDiffer_KeepsTheDerivativeOfTheOneFurthestFromZero()
    {
        AssertDual(-3, 5, Furthest(new Dual(-3, 5), new Dual(2, 7)));

        static T Furthest<T>(T a, T b) where T : INumberBase<T> => T.MaxMagnitude(a, b);
    }

    private static void AssertDual(double value, double derivative, Dual actual)
    {
        // Assert.Equal on two duals would compare only their values
        Assert.Equal((value, derivative), (actual.Value, actual.Derivative));
    }

    private static void AssertClose(double value, double derivative, Dual actual)
    {
        // each function rounds a few times, and the numbers are below 40, so a few times 40 * 1e-16
        Assert.Equal(value, actual.Value, 1e-13);
        Assert.Equal(derivative, actual.Derivative, 1e-13);
    }
}
