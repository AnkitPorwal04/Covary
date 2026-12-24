using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

namespace Covary.Numerics.Tests.Optimization;

/// <summary>Programs where rounding decides whether a whole position is allowed, and why there is none.</summary>
public class IntegerProgramRoundingTests
{
    private const double Infinity = double.PositiveInfinity;

    [Theory]
    [InlineData(5)]
    [InlineData(1000)]
    public void Minimize_WhenOneInputIsAFraction_AgreesWithSolvingForItAtEveryPosition(double largest)
    {
        // whole x, and any y from 0 to 3. At one x, each constraint a * x + b * y <= limit is a limit on y alone, and the
        // best y is at an end of what they leave
        var random = new Random(1);
        var answers = 0;
        for (var trial = 0; trial < 200; trial++)
        {
            var inputs = random.Next(1, 4);
            double[] Row() => [.. Enumerable.Range(0, inputs + 1).Select(_ => Math.Round(Draw(random, largest)))];
            var costs = Row();
            var rows = Enumerable.Range(0, random.Next(1, 5)).Select(_ => Row()).ToArray();
            double[] limits = [.. rows.Select(row => Math.Round(Draw(random, 2 * largest)))];

            var best = Infinity;
            foreach (var x in Positions(inputs))
            {
                var (least, most) = (0.0, 3.0);
                foreach (var (row, limit) in rows.Zip(limits))
                {
                    var (b, rest) = (row[^1], limit - Sum(row, x));
                    if (b > 0) most = Math.Min(most, rest / b);
                    else if (b < 0) least = Math.Max(least, rest / b);
                    else if (rest < 0) most = -1;
                }

                if (least <= most) best = Math.Min(best, Sum(costs, x) + costs[^1] * (costs[^1] > 0 ? least : most));
            }

            IntegerProgram Solve() => IntegerProgram.Minimize(
                costs,
                [.. rows.Zip(limits, (row, limit) => AtMost(row, limit))],
                lower: new double[inputs + 1],
                upper: [.. costs.Select(_ => 3.0)],
                fractional: [inputs]);
            if (best == Infinity)
            {
                Assert.DoesNotContain("rounding", Assert.Throws<CalculationException>(Solve).Message);
                continue;
            }

            Assert.Equal(best, Solve().Value, 1e-12 * largest);
            answers++;
        }

        Assert.InRange(answers, 60, 180);
    }

    [Fact]
    public void Maximize_WhenTheLimitsOfAnInputMeet_AllowsOnlyRounding()
    {
        // 0.3 / 0.1 is 2.9999999999999996, and 3 * 0.1 * 10 is 3.0000000000000004
        Assert.Equal(3, IntegerProgram.Maximize([1], [], lower: [3], upper: [0.3 / 0.1]).Value);
        Assert.Equal(3, IntegerProgram.Minimize([1], [], lower: [3 * 0.1 * 10], upper: [3]).Value);

        Assert.Throws<ArgumentException>("lower", () => IntegerProgram.Maximize([1], [], [3], [3 - 1e-9]));

        // a fraction has the limit as it is written
        Assert.Throws<ArgumentException>(
            "lower", () => IntegerProgram.Maximize([1], [], [3], [0.3 / 0.1], fractional: [0]));
    }

    [Fact]
    public void Minimize_WhenTheValueHasNoEnd_FirstLooksForAWholePosition()
    {
        // y can rise for ever, but no whole x has 2x = 1
        double[] half = [2, 0];
        AssertFails("has a fraction", () => IntegerProgram.Minimize([0, -1], [Exactly(half, 1)], [0, 0]));
        AssertFails("has a fraction", () => IntegerProgram.Maximize([0, 1], [Exactly(half, 1)], [0, 0]));

        AssertFails("fall without end, as nothing stops input 1",
            () => IntegerProgram.Minimize([0, -1], [Exactly(half, 2)], [0, 0]));
        AssertFails("rise without end, as nothing stops input 1",
            () => IntegerProgram.Maximize([0, 1], [Exactly(half, 1)], [0, 0], fractional: [0]));

        // 2x - 2y is even, but x and y can go on for ever
        AssertFails("in 100 branches, and there may be none",
            () => IntegerProgram.Maximize([1, 1], [Exactly([2, -2], 1)], [0, 0], maxBranches: 100));

        // 0.6 keeps these limits, so they are not in conflict
        AssertFails("has a fraction", () => IntegerProgram.Minimize([1], [AtMost([1], 0.7)], [0.5], [1.5]));
    }

    [Fact]
    public void Minimize_WhenABranchIsImpossible_LooksInTheOthers()
    {
        // 4x + 4y + 2z <= 36 leaves a few hundred positions, and trying them all gives 29 at (5, 4, 0)
        // a slope of 0 came out as 1e-17 beside a limit that is missing, which hid that one branch is impossible
        LinearConstraint[] constraints =
        [
            AtLeast([4, -1, 1], 14),
            AtMost([-3, 0, -2], -14),
            AtMost([4, 4, 2], 36),
            AtLeast([0, 3, 1], 11),
            AtMost([3, -1, 3], 11)
        ];

        var program = IntegerProgram.Minimize([5, 1, 3], constraints, lower: [0, 0, 0]);

        Assert.Equal([5, 4, 0], program.Position.AsSpan().ToArray());
        Assert.Equal(29, program.Value);
    }

    [Fact]
    public void Minimize_WhenASmallSlopeHasALargeLimit_CountsIt()
    {
        // a slope below 1e-10 proves that a branch is impossible, because its limit is 1e8. The value is that of HiGHS
        var program = IntegerProgram.Minimize(
            [0, 0, 0, 0, 4, 0, 0],
            [
                AtLeast([-1000, -3, -1, 0, 5000, 0, -2000], 150020014),
                AtMost([111, -9, -6000, 0, 111, 0, -4], 121069981),
                Between([8, -3000, -296, 0, 259, 0, 2], 0, 13543978),
                Exactly([-9000, 0, 4, -37, -6000, -1, -4], -119873),
                AtMost([1, 0, 0, 0, 0, 0, 5000], 51631799)
            ],
            lower: [-20003, -Infinity, -20004, -6, 0, -4, 9997],
            upper: [0, 4, -20000, 0, 30000, 0, 10003]);

        Assert.Equal(120000, program.Value);
    }

    private static void AssertFails(string reason, Func<IntegerProgram> solve) =>
        Assert.Contains(reason, Assert.Throws<CalculationException>(solve).Message);

    private static double Draw(Random random, double largest) => largest * (2 * random.NextDouble() - 1);

    /// <summary>The sum of the factors times x. A factor beyond the end of x is left out.</summary>
    private static double Sum(ReadOnlySpan<double> factors, double[] x)
    {
        var sum = 0.0;
        for (var j = 0; j < x.Length; j++) sum += factors[j] * x[j];

        return sum;
    }

    private static bool Keeps(LinearConstraint[] constraints, double[] x) =>
        constraints.All(limit => Sum(limit.Factors, x) >= limit.Lower && Sum(limit.Factors, x) <= limit.Upper);

    /// <summary>Every position with whole inputs from 0 to 3.</summary>
    private static IEnumerable<double[]> Positions(int inputs) =>
        Enumerable.Range(0, 1 << 2 * inputs).Select(k =>
            Enumerable.Range(0, inputs).Select(j => (double)(k >> 2 * j & 3)).ToArray());
}
