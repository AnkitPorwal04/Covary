using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class DifferentialEquationUntilTests
{
    [Fact]
    public void Until_WhenABallIsThrownUp_EndsWhereItLands()
    {
        // up at 10 m/s, it lands after 2 * 10 / 9.81 seconds, at the same speed
        var flight = Fly(from: 0, to: 60, height: 0, speed: 10);

        Assert.Equal(20 / 9.81, flight.Times[^1], 1e-14);
        Assert.Equal(0, flight.Values[^1][0], 1e-13);
        Assert.Equal(-10, flight.Values[^1][1], 1e-13);

        // the path goes on to there, and no further
        Assert.Equal(5, flight.At(10 / 9.81 - 5 / 9.81)[1], 1e-13);
        Assert.Throws<ArgumentOutOfRangeException>("time", () => flight.At(3));
    }

    [Fact]
    public void Until_WhenTheFallIsFarShorterThanAStep_IsNotMissed()
    {
        // a fall of 1 micron takes root(2 * 1e-6 / 9.81) seconds, about 0.0005, and the first step is 0.6
        var fall = Fly(from: 0, to: 60, height: 1e-6, speed: 0);

        Assert.Equal(1, fall.Times[^1] / Math.Sqrt(2e-6 / 9.81), 1e-9);
    }

    [Fact]
    public void Until_WhenABallBouncesInALoop_FindsEveryBounce()
    {
        // it keeps 80% of its speed, so the flights take 2 * 10 / 9.81 * (1 + 0.8 + 0.8^2 + ...) seconds in all
        var (time, speed) = (0.0, 10.0);
        for (var bounce = 0; bounce < 200; bounce++)
        {
            var flight = Fly(time, to: 60, height: 0, speed);
            (time, speed) = (flight.Times[^1], -0.8 * flight.Values[^1][1]);
        }

        Assert.Equal(100 / 9.81, time, 1e-11);
    }

    [Fact]
    public void Until_WhenItIsTrueAtTheStart_FindsAShortTimeWhenItIsFalse()
    {
        // each flight goes on from where the last one ended, about 1e-15 below 0, so y < 0 is true at its start
        var (time, state) = (0.0, Vector<double>.From([0, 10]));
        for (var bounce = 0; bounce < 50; bounce++)
        {
            var flight = Fly(time, to: 60, state[0], state[1]);
            var end = flight.Values[^1];
            (time, state) = (flight.Times[^1], Vector<double>.From([end[0], -0.8 * end[1]]));
        }

        Assert.Equal(100 / 9.81 * (1 - Math.Pow(0.8, 50)), time, 1e-10);

        // up at 1 m/s it is back after 0.2 seconds, and the longest step is 0.6
        var throwUp = DifferentialEquation.SolveAdaptively(
            (_, y) => Vector<double>.From([y[1], -9.81]),
            Vector<double>.From([0, 1]),
            range: (0, 60),
            tolerance: 1e-10,
            until: (_, y) => y[0] <= 0);

        Assert.Equal(2 / 9.81, throwUp.Times[^1], 1e-13);
    }

    [Fact]
    public void Until_WhenAnOrbitComesBack_FindsItsPeriod()
    {
        // it starts on the x axis and moves up, so y >= 0 is true at first, and again after one orbit of 2 * pi
        static Vector<double> Slope(double t, Vector<double> y)
        {
            var pull = -Math.Pow(y[0] * y[0] + y[1] * y[1], -1.5);
            return Vector<double>.From([y[2], y[3], pull * y[0], pull * y[1]]);
        }

        var orbit = DifferentialEquation.SolveAdaptively(
            Slope,
            Vector<double>.From([1.5, 0, 0, Math.Sqrt(1 / 3.0)]),
            range: (0, 100),
            tolerance: 1e-10,
            until: (_, y) => y[1] >= 0);

        Assert.Equal(2 * Math.PI, orbit.Times[^1], 1e-8);
    }

    [Fact]
    public void Until_WhenAValueGrowsPastALimit_EndsThere()
    {
        // y = e^t is 100 at t = log(100)
        var growth = DifferentialEquation.SolveAdaptively(
            (_, y) => y, initial: 1, range: (0, 10), tolerance: 1e-10, until: (_, y) => y >= 100);

        Assert.Equal(Math.Log(100), growth.Times[^1], 1e-9);
        Assert.Equal(100, growth.Values[^1], 1e-12);
    }

    [Theory]
    [InlineData(0, 10)]
    [InlineData(10, 0)]
    public void Until_WhenItOnlyLooksAtTheTime_EndsExactlyThen(double from, double to)
    {
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => y, initial: 1, (from, to), tolerance: 1e-8, until: (t, _) => from < to ? t >= 5 : t <= 5);

        Assert.Equal(5, path.Times[^1]);
        Assert.Equal(1, path.Values[^1] / Math.Exp(5 - from), 1e-6);
    }

    [Theory]
    [InlineData(0, 10, "add || t >= 10 to until")]
    [InlineData(10, 0, "add || t <= 0 to until")]
    public void Until_WhenItNeverBecomesTrue_ThrowsCalculationException(double from, double to, string advice)
    {
        var error = Assert.Throws<CalculationException>(() => DifferentialEquation.SolveAdaptively(
            (_, y) => -y, initial: 1, (from, to), tolerance: 1e-8, until: (_, y) => y < 0));

        Assert.Contains($"did not become true at any step from t = {from} to {to}", error.Message);
        Assert.Contains(advice, error.Message);
    }

    [Fact]
    public void Until_WhenItIsTheWrongWayRound_AsksAboutIt()
    {
        // somebody who means "go on until y is below 0.5", and writes what is true on the way there
        Trajectory<double> Solve(double to) => DifferentialEquation.SolveAdaptively(
            (_, y) => -y, initial: 1, range: (0, to), tolerance: 1e-8, until: (_, y) => y > 0.5);

        var error = Assert.Throws<CalculationException>(() => Solve(to: 0.5));
        Assert.Contains("true at every step from t = 0 to 0.5", error.Message);
        Assert.Contains("the wrong way round", error.Message);

        // once y is below 0.5 it was true at first, and not at every step
        Assert.Contains("did not become true", Assert.Throws<CalculationException>(() => Solve(to: 5)).Message);
    }

    [Theory]
    [InlineData(100, 4.605170185988091)] // log(100)
    [InlineData(1e6, 10)]
    public void Until_WhenAskedWhetherItEverHappens_EndsThereOrAtTheEnd(double limit, double expected)
    {
        const double end = 10;

        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => y, initial: 1, range: (0, end), tolerance: 1e-10, until: (t, y) => y >= limit || t >= end);

        Assert.Equal(expected, path.Times[^1], 1e-8);
        Assert.Equal(limit == 100, path.Values[^1] >= limit);
    }

    [Fact]
    public void Until_WhenItComesAndGoesWithinOneStep_IsMissed()
    {
        // the longest step is 1/100 of the range, which is 0.1 here
        Trajectory<double> Solve(double width) => DifferentialEquation.SolveAdaptively(
            (_, _) => 1, initial: 0, range: (0, 10), tolerance: 1e-8, until: (t, _) => t > 5.01 && t < 5.01 + width);

        Assert.Throws<CalculationException>(() => Solve(width: 0.05));
        Assert.Equal(5.01, Solve(width: 0.15).Times[^1], 1e-14);
    }

    [Fact]
    public void Until_WhenItChangesItsVector_DoesNotChangeThePath()
    {
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => y, Vector<double>.From([1]), range: (0, 1), tolerance: 1e-8, until: (t, y) =>
            {
                y[0] = -1;
                return t >= 1;
            });

        Assert.Equal(Math.E, path.Values[^1][0], 1e-7);
    }

    private static Trajectory<Vector<double>> Fly(double from, double to, double height, double speed) =>
        DifferentialEquation.SolveAdaptively(
            (_, y) => Vector<double>.From([y[1], -9.81]),
            Vector<double>.From([height, speed]),
            (from, to),
            tolerance: 1e-10,
            until: (_, y) => y[0] < 0);
}
