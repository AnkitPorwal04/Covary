using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Optimization;

public class DifferentialEvolutionTests
{
    private static readonly DifferentialEvolution Search = new(tolerance: 1e-6, maxIterations: 5000);

    [Fact]
    public void Minimize_WhenThereAreManyValleys_FindsTheLowestWhereBfgsStopsInTheNearest()
    {
        // Rastrigin's function, moved: a bowl with a valley near every whole number, and 0 at the bottom of the lowest
        double[] lowest = [1.5, -2.25, 0.75];
        double Rastrigin(Vector<double> p) => lowest.Select((l, i) => p[i] - l)
            .Sum(d => d * d + 10 - 10 * Math.Cos(2 * Math.PI * d));

        var found = Search.Minimize(Rastrigin, lower: [-5, -5, -5], upper: [5, 5, 5], new Random(1));

        Assert.Equal(TerminationReason.Converged, found.Reason);
        Assert.Equal(0, found.Value, precision: 8);
        Assert.All(lowest, (l, i) => Assert.Equal(l, found.Position[i], precision: 5));

        var nearest = new LimitedMemoryBfgs<double>(tolerance: 1e-5, maxIterations: 1000)
            .Minimize(Rastrigin, [4, 4, 4]);
        Assert.True(nearest.Value > 10);
    }

    [Fact]
    public void Minimize_WhenRunTwentyTimes_FindsTheLowestValleyInMost()
    {
        // Griewank's function has thousands of valleys in this box, and 0 where every input is 0
        static double Griewank(Vector<double> p) =>
            1 + p.Dot(p) / 4000
            - Enumerable.Range(0, 5).Aggregate(1.0, (all, i) => all * Math.Cos(p[i] / Math.Sqrt(i + 1)));

        // if two of the three candidates behind a trial may be the same, only about 8 of 20 runs find it
        var random = new Random(1);
        var found = Enumerable.Range(0, 20).Count(_ => Search.Minimize(
            Griewank, [-600, -600, -600, -600, -600], [500, 500, 500, 500, 500], random).Value < 1e-6);

        Assert.InRange(found, 16, 20);
    }

    [Fact]
    public void Minimize_WhenTheLowestPointIsOnALimit_ReturnsTheLimitExactly()
    {
        // the "eggholder" function. The answer, -959.6407 at (512, 404.2319), is from the collection of functions of
        // Surjanovic and Bingham, https://www.sfu.ca/~ssurjano/egg.html
        static double Eggholder(Vector<double> p) =>
            -(p[1] + 47) * Math.Sin(Math.Sqrt(Math.Abs(p[1] + p[0] / 2 + 47)))
            - p[0] * Math.Sin(Math.Sqrt(Math.Abs(p[0] - (p[1] + 47))));

        // one run finds it about seven times in ten
        var random = new Random(1);
        var best = Enumerable.Range(0, 5)
            .Select(_ => Search.Minimize(Eggholder, [-512, -512], [512, 512], random))
            .MinBy(result => result.Value)!;

        Assert.Equal(-959.6407, best.Value, precision: 4);
        Assert.Equal(512, best.Position[0]);
        Assert.Equal(404.2319, best.Position[1], precision: 3);
    }

    [Fact]
    public void Minimize_WhenInputsDependOnEachOther_FollowsTheCurvedValley()
    {
        // Rosenbrock's function has one valley, narrow and curved, with 0 where every input is 1
        var found = Search.Minimize(p => TestObjectives.Rosenbrock(p).Value, [-5, -5], [10, 10], new Random(1));

        Assert.Equal(TerminationReason.Converged, found.Reason);
        Assert.Equal(1, found.Position[0], precision: 5);
        Assert.Equal(1, found.Position[1], precision: 5);
    }

    [Fact]
    public void Minimize_WhenTheObjectiveJumps_FindsTheLowestStep()
    {
        // boxes of 12 hold at least 100 items from 9 boxes on, and each costs 5. Fewer cost 1 for each item left over
        static double Cost(Vector<double> p)
        {
            var boxes = Math.Floor(p[0]);
            return 5 * boxes + 1 * Math.Max(0, 100 - 12 * boxes);
        }

        // 8 boxes and 4 left over cost 44, and 9 boxes cost 45
        var found = Search.Minimize(Cost, [0], [50], new Random(1));

        Assert.Equal(44, found.Value);
        Assert.Equal(8, Math.Floor(found.Position[0]));
    }

    [Fact]
    public void Minimize_WhenItRuns_StaysInTheBoxAndAsksForAsManyValuesAsItSays()
    {
        var calls = 0;
        double Cost(Vector<double> p)
        {
            calls++;
            Assert.InRange(p[0], 2, 3);
            Assert.Equal(7, p[1]);
            var value = -p[0] * p[1];
            p[0] = double.NaN; // the search must not mind

            return value;
        }

        // two equal limits hold an input where it is
        var found = new DifferentialEvolution(1e-6, maxIterations: 3).Minimize(Cost, [2, 7], [3, 7], new Random(1));

        Assert.Equal(TerminationReason.MaximumIterations, found.Reason);
        Assert.Equal(3, found.Iterations);
        Assert.Equal(20 * (1 + 3), calls);
        Assert.Equal([3, 7], found.Position.ToArray());
    }

    [Fact]
    public void Minimize_WhenTheObjectiveIsFlat_KeepsMovingToNewPoints()
    {
        var asked = new List<double>();
        double Flat(Vector<double> p)
        {
            asked.Add(p[0]);
            return 1;
        }

        var found = new DifferentialEvolution(1e-6, maxIterations: 20).Minimize(Flat, [0], [1], new Random(1));

        // the first candidate has moved, and most trials went to a new point, or to a limit
        double[] inside = [.. asked.Where(x => x is > 0 and < 1)];
        Assert.NotEqual(asked[0], found.Position[0]);
        Assert.True(inside.Distinct().Count() > 0.7 * inside.Length);
    }

    [Fact]
    public void Minimize_WhenTheUnitsChange_TakesTheSamePath()
    {
        // a power of 2 does not round, so every number must be the same
        static double Cost(double x, double y) => Math.Pow(x - 0.3, 2) + Math.Abs(y - 0.7) + Math.Sin(20 * x);
        var unit = Math.ScaleB(1, 300);

        var found = Search.Minimize(p => Cost(p[0], p[1]), [0, 0], [1, 1], new Random(3));
        var scaled = Search.Minimize(p => Cost(p[0] / unit, p[1]), [0, 0], [unit, 1], new Random(3));

        Assert.Equal(found.Value, scaled.Value);
        Assert.Equal(found.Iterations, scaled.Iterations);
        Assert.Equal(found.Position[0], scaled.Position[0] / unit);
    }

    [Fact]
    public void Minimize_WhenThereIsNoValueInPlaces_SearchesTheRest()
    {
        // log(x) is NaN below 0
        var found = Search.Minimize(p => p[0] - Math.Log(p[0]), [-10], [10], new Random(1));
        Assert.Equal(1, found.Position[0], precision: 5);

        var nowhere = new DifferentialEvolution(1e-6, 10).Minimize(_ => double.NaN, [-10], [10], new Random(1));
        Assert.Equal(TerminationReason.NumericalFailure, nowhere.Reason);
    }

    [Fact]
    public void Minimize_WhenTheArgumentsAreWrong_ThrowsNamingThem()
    {
        static double Cost(Vector<double> p) => p[0];
        var random = new Random(1);

        Assert.Throws<ArgumentOutOfRangeException>("tolerance", () => new DifferentialEvolution(0, 100));
        Assert.Throws<ArgumentOutOfRangeException>("maxIterations", () => new DifferentialEvolution(1e-6, -1));
        Assert.Throws<ArgumentNullException>("objective", () => Search.Minimize(null!, [0], [1], random));
        Assert.Throws<ArgumentNullException>("random", () => Search.Minimize(Cost, [0], [1], null!));
        Assert.Throws<ArgumentException>("lower", () => Search.Minimize(Cost, [], [], random));
        Assert.Throws<ArgumentException>("upper", () => Search.Minimize(Cost, [0, 0], [1], random));
        Assert.Throws<ArgumentException>("lower", () => Search.Minimize(Cost, [2], [1], random));
        Assert.Throws<ArgumentException>("upper", () => Search.Minimize(Cost, [0], [double.PositiveInfinity], random));
        Assert.Throws<ArgumentException>(
            "upper", () => Search.Minimize(Cost, [double.MinValue], [double.MaxValue], random));
    }
}
