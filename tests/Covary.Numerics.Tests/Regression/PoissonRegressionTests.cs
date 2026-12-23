using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Regression;

public class PoissonRegressionTests
{
    // the last step moves the line by less than 1e-5, and leaves about the square of that
    // the standard errors belong to the line before that step, so they have about 5 digits
    private const double Tolerance = 1e-8;

    [Fact]
    public void Fit_WhenGivenTwoGroups_FindsTheirMeansAndTheRatio()
    {
        // the curve has a free value for each group, so it gives their means, 4 and 16. The slope is log(16 / 4)
        var fit = TwoGroups();

        Assert.Equal(4, fit.Predict(0), Tolerance);
        Assert.Equal(16, fit.Predict(1), Tolerance);
        Assert.Equal(Math.Log(4), fit.Intercept, Tolerance);
        Assert.Equal(Math.Log(4), fit.Slopes[0], Tolerance);
    }

    [Fact]
    public void StandardErrorOfSlope_WhenCountsVaryTwiceAsMuch_IsRootTwoTimesThatOfAPoisson()
    {
        // (2 - 4)^2 / 4 + (6 - 4)^2 / 4 + (12 - 16)^2 / 16 + (20 - 16)^2 / 16 = 4, with 4 - 2 degrees of freedom
        var fit = TwoGroups();

        Assert.Equal(2, fit.Dispersion, Tolerance);

        // the log of a ratio of two Poisson totals, 8 and 32, has variance 1/8 + 1/32
        Assert.Equal(Math.Sqrt(2 * (1.0 / 8 + 1.0 / 32)), fit.StandardErrorOfSlope(0), 1e-5);
    }

    [Fact]
    public void Results_WhenOneNumberGoesIn_AgreeWithManyDigits()
    {
        // expected values from Newton's method with 40 digits, in mpmath
        var fit = PoissonRegression.Fit([1, 2, 3, 4, 5, 6, 7, 8], [2, 1, 6, 3, 4, 12, 7, 20]);

        Assert.Equal(0.11766776092917, fit.Intercept, Tolerance);
        Assert.Equal(0.33898446699258, fit.Slopes[0], Tolerance);
        Assert.Equal(1.4429362094034, fit.Dispersion, Tolerance);
        Assert.Equal(0.0837208942563, fit.StandardErrorOfSlope(0), 1e-6);

        var slope = fit.ConfidenceIntervalForSlope(0, 0.95);
        Assert.Equal(0.134126818648, slope.Lower, 1e-5);
        Assert.Equal(0.543842115337, slope.Upper, 1e-5);

        var test = fit.TestSlope(0);
        Assert.Equal(4.04898287344, test.Statistic, 1e-4);
        Assert.Equal(0.00673387433155, test.PValue, 1e-6);
        Assert.Equal(6, test.NullDistribution.DegreesOfFreedom);

        var interval = fit.ConfidenceIntervalAt(9, 0.95);
        Assert.Equal(23.772464660563, fit.Predict(9), 1e-6);
        Assert.Equal(11.6210880886, interval.Lower, 1e-3);
        Assert.Equal(48.6297041833, interval.Upper, 1e-3);
    }

    [Fact]
    public void Results_WhenCountsVaryLessThanAPoisson_AreThoseOfAPoisson()
    {
        // expected values from mpmath, as above, with a dispersion of 1 in the standard errors
        var x = Matrix<double>.From(
            [[0, 0.5], [1, -0.2], [0, 1.1], [1, 0.3], [0, -0.7], [1, 1.5], [0, 0.1], [1, -1]]);

        var fit = PoissonRegression.Fit(x, [1, 3, 4, 2, 0, 9, 2, 1]);

        Assert.Equal(0.15667410953694, fit.Intercept, Tolerance);
        AssertClose([0.66899813280936, 0.92787317275857], fit.Slopes, Tolerance);
        Assert.Equal(0.51649894534376, fit.Dispersion, Tolerance);
        Assert.Equal(0.465411146222, fit.StandardErrorOfSlope(0), 1e-5);

        var interval = fit.ConfidenceIntervalAt([1, 0.5], 0.95);
        Assert.Equal(3.6313657919052, fit.Predict([1, 0.5]), Tolerance);
        Assert.Equal(1.75978106746, interval.Lower, 1e-4);
        Assert.Equal(7.49344208689, interval.Upper, 1e-4);
    }

    [Fact]
    public void ConfidenceIntervalAt_WhenAllCountsAreEqual_IsNotCertain()
    {
        // 15 events in all have a Poisson standard deviation of root(15), so the log of the mean has 1 / root(15)
        var fit = PoissonRegression.Fit([1, 2, 3, 4, 5], [3, 3, 3, 3, 3]);

        var interval = fit.ConfidenceIntervalAt(3, 0.95);

        var margin = new StudentT(3).Quantile(0.975) / Math.Sqrt(15);
        Assert.Equal(3 * Math.Exp(-margin), interval.Lower, 1e-12);
        Assert.Equal(3 * Math.Exp(margin), interval.Upper, 1e-12);
    }

    [Fact]
    public void Fit_WhenTwoTownsHaveOneRate_AddsUpTheirCasesAndTheirPeople()
    {
        // 3 cases among 1,000 people and 7 among 4,000, in thousands: 10 cases among 5, so the rate is 2
        var fit = PoissonRegression.Fit(new Matrix<double>(2, 0), [3, 7], exposures: [1, 4]);

        Assert.Equal(2, fit.Predict([]), Tolerance);

        // the towns expect 2 and 8, so the dispersion is ((3 - 2)^2 / 2 + (7 - 8)^2 / 8) / (2 - 1)
        Assert.Equal(0.625, fit.Dispersion, Tolerance);

        // the log of a Poisson total of 10 has a variance of 1/10
        var margin = new StudentT(1).Quantile(0.975) * Math.Sqrt(0.1);
        Assert.Equal(2 * Math.Exp(-margin), fit.ConfidenceIntervalAt([], 0.95).Lower, 1e-5);
    }

    [Fact]
    public void Fit_WhenGivenShipsThatServedForDifferentTimes_AgreesWithR()
    {
        // damage to 34 groups of ships, from McCullagh and Nelder, and in R as MASS::ships. The columns are the type,
        // the year they were built, the first year of the period, the months of service and the incidents
        (char Type, int Year, int Period, double Months, int Incidents)[] ships =
        [
            ('A', 60, 60, 127, 0), ('A', 60, 75, 63, 0), ('A', 65, 60, 1095, 3), ('A', 65, 75, 1095, 4),
            ('A', 70, 60, 1512, 6), ('A', 70, 75, 3353, 18), ('A', 75, 75, 2244, 11),
            ('B', 60, 60, 44882, 39), ('B', 60, 75, 17176, 29), ('B', 65, 60, 28609, 58), ('B', 65, 75, 20370, 53),
            ('B', 70, 60, 7064, 12), ('B', 70, 75, 13099, 44), ('B', 75, 75, 7117, 18),
            ('C', 60, 60, 1179, 1), ('C', 60, 75, 552, 1), ('C', 65, 60, 781, 0), ('C', 65, 75, 676, 1),
            ('C', 70, 60, 783, 6), ('C', 70, 75, 1948, 2), ('C', 75, 75, 274, 1),
            ('D', 60, 60, 251, 0), ('D', 60, 75, 105, 0), ('D', 65, 60, 288, 0), ('D', 65, 75, 192, 0),
            ('D', 70, 60, 349, 2), ('D', 70, 75, 1208, 11), ('D', 75, 75, 2051, 4),
            ('E', 60, 60, 45, 0), ('E', 65, 60, 789, 7), ('E', 65, 75, 437, 7), ('E', 70, 60, 1157, 5),
            ('E', 70, 75, 2161, 12), ('E', 75, 75, 542, 1)
        ];
        var x = Matrix<double>.Create(ships.Length, 6, (i, j) =>
            j < 4 ? (ships[i].Type == "BCDE"[j] ? 1 : 0) : j == 4 ? ships[i].Year : ships[i].Period);

        var fit = PoissonRegression.Fit(
            x, [.. ships.Select(ship => ship.Incidents)], [.. ships.Select(ship => ship.Months)]);

        // glm(incidents ~ offset(log(service)) + type + year + period, poisson) in R, from a course of Purdue
        // University (stat526, 2018), which also has the dispersion and the standard errors that allow for it
        Assert.Equal(-10.079076, fit.Intercept, tolerance: 1e-6);
        AssertClose([-0.546090, -0.632631, -0.232257, 0.405975, 0.042247, 0.023705], fit.Slopes, 1e-6);
        Assert.Equal(2.438925, fit.Dispersion, tolerance: 1e-6);
        Assert.Equal(0.27863, fit.StandardErrorOfSlope(0), tolerance: 1e-5);
        Assert.Equal(0.01264, fit.StandardErrorOfSlope(5), tolerance: 1e-5);

        // whether the type matters: from mpmath, with 40 digits
        var type = fit.TestSlopes(0..4);
        Assert.Equal(2.59679137171282, type.Statistic, 1e-8);
        Assert.Equal(0.0586693033206, type.PValue, 1e-8);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1000)]
    [InlineData(1e100)]
    public void Fit_WhenExposuresHaveAnotherUnit_OnlyChangesTheIntercept(double scale)
    {
        // from mpmath, as above. In a unit that is 1,000 times smaller, the rate is too
        double[] x = [1, 2, 3, 4, 5, 6];
        int[] y = [1, 0, 6, 3, 4, 12];
        double[] exposures = [1, 0.5, 4, 2, 1.5, 3];

        var fit = PoissonRegression.Fit(x, y, [.. exposures.Select(exposure => scale * exposure)]);

        Assert.Equal(-0.766030111682482 - Math.Log(scale), fit.Intercept, Tolerance);
        Assert.Equal(0.353178023981419, fit.Slopes[0], Tolerance);
        Assert.Equal(0.227333584784994, fit.Dispersion, Tolerance);
        Assert.Equal(0.141667159345, fit.StandardErrorOfSlope(0), 1e-5);
    }

    [Fact]
    public void Fit_WhenThereAreNoInputs_GivesTheMean()
    {
        var fit = PoissonRegression.Fit(new Matrix<double>(4, 0), [1, 0, 5, 2]);

        Assert.Equal(2, fit.Predict([]), 1e-15);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(200_000_000)] // their sum is more than an int can hold
    public void Fit_WhenCountsAreLarge_KeepsTheSlope(int size)
    {
        // the slope does not change if every count is so many times as large. 0.5411401504462 is from mpmath
        int[] y = [1, 0, 3, 2, 5, 9];

        var fit = PoissonRegression.Fit([1, 2, 3, 4, 5, 6], [.. y.Select(count => size * count)]);

        Assert.Equal(0.5411401504462, fit.Slopes[0], Tolerance);
    }

    [Fact]
    public void Fit_WhenAZeroIsFarAway_LeavesTheOthersTheirSay()
    {
        // at -2000 the mean rounds to 0, so with or without that point the curve is the same
        double[] x = [1, 2, 3, 4, 5, 6];
        int[] y = [1, 0, 3, 2, 5, 9];
        var expected = PoissonRegression.Fit(x, y);

        var fit = PoissonRegression.Fit([.. x, -2000], [.. y, 0]);

        Assert.Equal(expected.Slopes[0], fit.Slopes[0], Tolerance);
        Assert.Equal(4 * expected.Dispersion, 5 * fit.Dispersion, 1e-7);
    }

    [Fact]
    public void Fit_WhenOneCountIsMuchLarger_FindsTheSteepCurve()
    {
        // the counts add up to 1001, and so do the means. A whole step from the start goes much too far
        var fit = PoissonRegression.Fit([0, 1, 2, 3], [0, 0, 1, 1000]);

        double[] means = [fit.Predict(0), fit.Predict(1), fit.Predict(2), fit.Predict(3)];
        Assert.Equal(1001, means.Sum(), 1e-6);
        Assert.Equal(2 * 1 + 3 * 1000, means.Select((mean, x) => x * mean).Sum(), 1e-6);
    }

    [Fact]
    public void Fit_WhenSamplesAreHard_ThrowsForThoseThatAreSeparated()
    {
        // linear programming (scipy.optimize.linprog) found these samples to be separated, and the others not
        int[] separated =
        [
            10, 12, 17, 32, 34, 35, 39, 42, 50, 54, 64, 78, 89, 92, 97, 98, 101, 102, 112, 117, 138, 143, 153, 167,
            172, 187, 197
        ];
        var random = new Random(1);

        var refused = Enumerable.Range(0, 200).Where(sample => Refuses(sample % 5)).ToArray();

        Assert.Equal(separated, refused);

        bool Refuses(int kind)
        {
            var x = HardInputs.Draw(kind, random);
            var y = Enumerable.Range(0, x.Rows)
                .Select(i => new Poisson(Math.Exp(Math.Min(x[i, 0], 5) - 2)).Sample(random)).ToArray();
            if (y.All(count => count == 0)) return false;

            try
            {
                PoissonRegression.Fit(x, y);
                return false;
            }
            catch (CalculationException error)
            {
                // where two inputs are almost equal, rounding can hide the separation, and the message names that
                if (kind != 3) Assert.Contains("separates some zeros", error.Message);
                return true;
            }
        }
    }

    [Fact]
    public void Intervals_WhenCountsVaryFourTimesAsMuch_ContainTheTruthAsOftenAsTheySay()
    {
        // a negative binomial with the mean exp(1 + 0.3 * x) and four times the variance of a Poisson
        const int Samples = 1_000;
        var normal = Normal.FromStandardDeviation(0, 1);
        var random = new Random(1);

        var (slopeHits, meanHits, poissonHits) = (0, 0, 0);
        for (var sample = 0; sample < Samples; sample++)
        {
            var x = normal.Sample(random, 60);
            var y = x.Select(value => NegativeBinomial
                .CountingFailures(Math.Exp(1 + 0.3 * value) / 3, 0.25).Sample(random)).ToArray();
            var fit = PoissonRegression.Fit(x, y);

            var slope = fit.ConfidenceIntervalForSlope(0, 0.95);
            if (slope.Lower <= 0.3 && 0.3 <= slope.Upper) slopeHits++;

            var mean = fit.ConfidenceIntervalAt(1, 0.95);
            if (mean.Lower <= Math.Exp(1.3) && Math.Exp(1.3) <= mean.Upper) meanHits++;

            // as if they were a Poisson
            var standardError = fit.StandardErrorOfSlope(0) / Math.Sqrt(fit.Dispersion);
            if (Math.Abs(fit.Slopes[0] - 0.3) <= 1.96 * standardError) poissonHits++;
        }

        AssertShare(0.95, slopeHits, Samples);
        AssertShare(0.95, meanHits, Samples);
        Assert.InRange(poissonHits, 0, 0.8 * Samples);
    }

    // ----- no answer ------

    [Fact]
    public void Fit_WhenNothingHappensInAGroup_NamesTheGroup()
    {
        // input 1 marks the group, which is the last three. The lower its mean, the more likely its counts
        var x = Matrix<double>.From([[1, 0], [2, 0], [3, 0], [4, 0], [2, 1], [3, 1], [4, 1]]);

        var error = Assert.Throws<CalculationException>(() => PoissonRegression.Fit(x, [2, 1, 4, 3, 0, 0, 0]));

        Assert.StartsWith("Input 1 separates some zeros", error.Message);
    }

    [Fact]
    public void Fit_WhenNothingHappensInTheGroupWithoutAColumn_PointsToThatGroup()
    {
        // the first three points are the group that was left out, as one has to be. The columns mark the other two
        var x = Matrix<double>.From([[0, 0], [0, 0], [0, 0], [1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1]]);
        int[] y = [0, 0, 0, 2, 0, 4, 3, 5, 1];

        var error = Assert.Throws<CalculationException>(() => PoissonRegression.Fit(x, y));

        Assert.Contains("merge a category of zeros, which may have no column", error.Message);

        // the advice works: without input 0, its group is merged with the one that was left out
        var merged = PoissonRegression.Fit(x.Column(1), y);
        Assert.Equal(1, merged.Predict(0), Tolerance);
    }

    [Fact]
    public void Fit_WhenAGroupHasOneEvent_FindsItsMean()
    {
        // one event in the group is enough, as one no is for a yes or no
        var fit = PoissonRegression.Fit([0, 0, 0, 1, 1, 1], [2, 3, 4, 0, 1, 0]);

        Assert.Equal(1.0 / 3, fit.Predict(1), Tolerance);
    }

    [Fact]
    public void Fit_WhenAnInputIsMadeFromAnother_SaysWhichOne()
    {
        var x = Matrix<double>.From([[1, 3], [2, 5], [3, 7], [4, 9], [5, 11]]);

        var error = Assert.Throws<CalculationException>(() => PoissonRegression.Fit(x, [1, 0, 2, 3, 3]));

        Assert.Contains("a linear combination of the others", error.Message);
    }

    [Fact]
    public void Fit_WhenPointsDoNotFit_Throws()
    {
        Assert.Throws<ArgumentException>("y", () => PoissonRegression.Fit([1, 2, 3], [1, 2]));
        Assert.Throws<ArgumentException>("x", () => PoissonRegression.Fit([1, 2], [1, 2]));
        Assert.Throws<ArgumentException>("x", () => PoissonRegression.Fit([1, double.NaN, 3], [1, 2, 3]));
        Assert.Throws<ArgumentException>("y", () => PoissonRegression.Fit([1, 2, 3], [1, -2, 3]));
        Assert.Throws<ArgumentException>("y", () => PoissonRegression.Fit([1, 2, 3], [0, 0, 0]));
        Assert.Throws<ArgumentException>("exposures", () => PoissonRegression.Fit([1, 2, 3], [1, 2, 3], [1, 2]));
        Assert.Throws<ArgumentException>("exposures", () => PoissonRegression.Fit([1, 2, 3], [1, 2, 3], [1, 0, 1]));
        Assert.Throws<ArgumentException>(
            "exposures", () => PoissonRegression.Fit([1, 2, 3], [1, 2, 3], [1, double.PositiveInfinity, 1]));
    }

    [Fact]
    public void Questions_WhenTheyDoNotFitTheCurve_Throw()
    {
        var fit = TwoGroups();

        Assert.Throws<ArgumentException>("x", () => fit.Predict([1, 2]));
        Assert.Throws<ArgumentException>("x", () => fit.Predict(double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.StandardErrorOfSlope(1));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.TestSlope(1));
        Assert.Throws<ArgumentOutOfRangeException>("input", () => fit.ConfidenceIntervalForSlope(-1, 0.95));
        Assert.Throws<ArgumentOutOfRangeException>("confidence", () => fit.ConfidenceIntervalAt(1, 95));
    }

    [Fact]
    public void Results_WhenSlopesAreChanged_StayThoseOfTheFit()
    {
        var fit = TwoGroups();
        var interval = fit.ConfidenceIntervalForSlope(0, 0.95);

        fit.Slopes[0] = 100;

        Assert.Equal(16, fit.Predict(1), Tolerance);
        Assert.Equal(interval, fit.ConfidenceIntervalForSlope(0, 0.95));
    }

    private static PoissonRegression TwoGroups() => PoissonRegression.Fit([0, 0, 1, 1], [2, 6, 12, 20]);
}
