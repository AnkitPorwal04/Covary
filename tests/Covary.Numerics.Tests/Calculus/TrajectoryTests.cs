using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class TrajectoryTests
{
    [Fact]
    public void At_WhenSolvedInOneStep_FindsTheMiddle()
    {
        // y' = 2t from 0 is y = t^2, which the Runge-Kutta method finds exactly
        var path = DifferentialEquation.Solve((t, _) => 2 * t, initial: 0, range: (0, 3), steps: 1);

        Assert.Equal(1, path.At(1), 1e-15);
        Assert.Equal(4, path.At(2), 1e-15);
    }

    [Theory]
    [InlineData(0, 10)]
    [InlineData(10, 0)]
    public void At_BetweenAllSteps_IsAsAccurateAsTheSteps(double from, double to)
    {
        // y' = -y / 2 is an object that cools down: y = 80 * exp(-t / 2)
        static double Exact(double t) => 80 * Math.Exp(-t / 2);

        Trajectory<double>[] paths =
        [
            DifferentialEquation.Solve((_, y) => -y / 2, Exact(from), (from, to), steps: 200),
            DifferentialEquation.SolveAdaptively((_, y) => -y / 2, Exact(from), (from, to), tolerance: 1e-10)
        ];

        foreach (var path in paths)
        {
            var middles = path.Times.Zip(path.Times.Skip(1), (t, next) => (t + next) / 2);
            Assert.All(middles, t => Assert.Equal(Exact(t), path.At(t), 1e-5));
        }
    }

    [Fact]
    public void At_ForAComet_AgreesWithManySmallSteps()
    {
        // it passes its star at t = pi, where a step is far shorter than elsewhere
        static Vector<double> Slope(double t, Vector<double> y)
        {
            var pull = -Math.Pow(y[0] * y[0] + y[1] * y[1], -1.5);
            return Vector<double>.From([y[2], y[3], pull * y[0], pull * y[1]]);
        }

        var initial = Vector<double>.From([1.9, 0, 0, Math.Sqrt(0.1 / 1.9)]);
        var path = DifferentialEquation.SolveAdaptively(Slope, initial, range: (0, 6), tolerance: 1e-8);

        for (var i = 0; i + 1 < path.Times.Length; i++)
        {
            var middle = (path.Times[i] + path.Times[i + 1]) / 2;
            var expected = DifferentialEquation.Solve(Slope, path.Values[i], (path.Times[i], middle), steps: 100);

            Assert.True((expected.Values[^1] - path.At(middle)).Norm < 1e-8);
        }
    }

    [Fact]
    public void At_WhenTimeIsOneOfTheSteps_GivesExactlyThatValue()
    {
        var path = DifferentialEquation.SolveAdaptively((t, y) => t - y, initial: 3, range: (2, -1), tolerance: 1e-6);
        var still = DifferentialEquation.SolveAdaptively((_, y) => y, initial: 3, range: (1, 1), tolerance: 1e-6);

        Assert.Equal(path.Values, path.Times.Select(path.At));
        Assert.Equal(3, still.At(1));
    }

    [Fact]
    public void At_WhenTimeIsOutsideTheRange_ThrowsArgumentOutOfRangeException()
    {
        var path = DifferentialEquation.Solve((_, y) => y, initial: 1, range: (2, 1), steps: 4);

        Assert.Throws<ArgumentOutOfRangeException>("time", () => path.At(0.9));
        Assert.Throws<ArgumentOutOfRangeException>("time", () => path.At(2.1));
        Assert.Throws<ArgumentOutOfRangeException>("time", () => path.At(double.NaN));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-13)]
    public void At_WhenASettingHasChanged_ThrowsUntilItIsPutBack(double amount)
    {
        // the first value is a million, so a change in the second must not be judged by the size of both
        var rate = 1.0;
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => Vector<double>.From([-y[0], -rate * y[1]]),
            Vector<double>.From([1e6, amount]),
            range: (0, 5),
            tolerance: 1e-6);
        var before = path.At(1.7)[1];

        rate = 1.001;
        var error = Assert.Throws<InvalidOperationException>(() => path.At(1.7));
        Assert.Contains("changed since", error.Message);

        rate = 1;
        Assert.Equal(before, path.At(1.7)[1]);
    }

    [Fact]
    public void At_WhenSlopeAddsInParallel_AllowsForRounding()
    {
        // which thread adds which numbers changes each time, and so do the last digits of the sum
        static double Sum()
        {
            var gate = new Lock();
            var total = 0.0;
            Parallel.For(0, 1000, () => 0.0, (i, _, part) => part + Math.Sin(i) / 10 + 0.001, part =>
            {
                lock (gate) total += part;
            });
            return total;
        }

        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => -Sum() * y, initial: 1, range: (0, 5), tolerance: 1e-8);

        for (var t = 0.01; t < 5; t += 0.05)
        {
            Assert.True(double.IsFinite(path.At(t)));
        }
    }

    [Fact]
    public void At_WhenVectorsAreReused_IsNotAffected()
    {
        // y' = 1 for both values, and slope writes every answer into the same vector
        var slope = new Vector<double>(2);
        var path = DifferentialEquation.Solve(
            (_, y) =>
            {
                y[0] = 100;
                slope[0] = slope[1] = 1;
                return slope;
            },
            Vector<double>.From([0, 5]),
            range: (0, 2),
            steps: 2);

        // the caller may change what At returns
        path.At(1)[0] = 100;

        Assert.Equal([1, 6], path.At(1).AsSpan().ToArray());
        Assert.Equal(1.5, path.At(1.5)[0], 1e-15);
    }

    [Fact]
    public void At_WhenTheCallerRaisesTheValues_StaysTheSame()
    {
        // a ball thrown up at 10 m/s is at 10t - 9.81 / 2 * t^2, whatever is done to the heights that were read
        var path = DifferentialEquation.SolveAdaptively(
            (_, y) => [y[1], -9.81], [0, 10], range: (0, 2), tolerance: 1e-8);

        foreach (var y in path.Values) y[0] += 100;

        Assert.Equal(10 * 1.51 - 9.81 / 2 * 1.51 * 1.51, path.At(1.51)[0], 1e-12);
    }

    [Fact]
    public void At_WhenTheCallerChangesTheTimes_StaysTheSame()
    {
        // y' = -y from 1 is exp(-t), also once the times that were read count from the year 2000
        var path = DifferentialEquation.SolveAdaptively((_, y) => -y, initial: 1, range: (0, 3), tolerance: 1e-8);

        for (var i = 0; i < path.Times.Length; i++) path.Times[i] += 2000;

        Assert.Equal(Math.Exp(-1.5), path.At(1.5), 1e-8);
    }

    [Fact]
    public void At_WhenTheCallerReversesTheTimesOfSeveralValues_StaysTheSame()
    {
        var path = DifferentialEquation.SolveAdaptively((_, y) => -y, [1, 2], range: (0, 3), tolerance: 1e-8);

        Array.Reverse(path.Times);

        Assert.Equal(2 * Math.Exp(-1.51), path.At(1.51)[1], 1e-8);
    }

    [Fact]
    public void At_WhenSlopeHasNoValueThere_ThrowsCalculationException()
    {
        var path = DifferentialEquation.Solve(
            (t, _) => t == 0.3 ? double.NaN : 1, initial: 0, range: (0, 1), steps: 1);

        var error = Assert.Throws<CalculationException>(() => path.At(0.3));

        Assert.Contains("no longer finite at t = 0.3", error.Message);
    }
}
