using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Regression;

public class MixedEffectsRegressionTests
{
    // the reaction times in ms of 18 drivers, a row for each, on ten days with three hours of sleep a night
    // from Belenky and others (2003), as printed in many papers under the name sleepstudy
    private static readonly double[] Reaction =
    [
        249.56, 258.7047, 250.8006, 321.4398, 356.8519, 414.6901, 382.2038, 290.1486, 430.5853, 466.3535,
        222.7339, 205.2658, 202.9778, 204.707, 207.7161, 215.9618, 213.6303, 217.7272, 224.2957, 237.3142,
        199.0539, 194.3322, 234.32, 232.8416, 229.3074, 220.4579, 235.4208, 255.7511, 261.0125, 247.5153,
        321.5426, 300.4002, 283.8565, 285.133, 285.7973, 297.5855, 280.2396, 318.2613, 305.3495, 354.0487,
        287.6079, 285, 301.8206, 320.1153, 316.2773, 293.3187, 290.075, 334.8177, 293.7469, 371.5811,
        234.8606, 242.8118, 272.9613, 309.7688, 317.4629, 309.9976, 454.1619, 346.8311, 330.3003, 253.8644,
        283.8424, 289.555, 276.7693, 299.8097, 297.171, 338.1665, 332.0265, 348.8399, 333.36, 362.0428,
        265.4731, 276.2012, 243.3647, 254.6723, 279.0244, 284.1912, 305.5248, 331.5229, 335.7469, 377.299,
        241.6083, 273.9472, 254.4907, 270.8021, 251.4519, 254.6362, 245.4523, 235.311, 235.7541, 237.2466,
        312.3666, 313.8058, 291.6112, 346.1222, 365.7324, 391.8385, 404.2601, 416.6923, 455.8643, 458.9167,
        236.1032, 230.3167, 238.9256, 254.922, 250.7103, 269.7744, 281.5648, 308.102, 336.2806, 351.6451,
        256.2968, 243.4543, 256.2046, 255.5271, 268.9165, 329.7247, 379.4445, 362.9184, 394.4872, 389.0527,
        250.5265, 300.0576, 269.8939, 280.5891, 271.8274, 304.6336, 287.7466, 266.5955, 321.5418, 347.5655,
        221.6771, 298.1939, 326.8785, 346.8555, 348.7402, 352.8287, 354.4266, 360.4326, 375.6406, 388.5417,
        271.9235, 268.4369, 257.2424, 277.6566, 314.8222, 317.2135, 298.1353, 348.1229, 340.28, 366.5131,
        225.264, 234.5235, 238.9008, 240.473, 267.5373, 344.1937, 281.1481, 347.5855, 365.163, 372.2288,
        269.8804, 272.4428, 277.8989, 281.7895, 279.1705, 284.512, 259.2658, 304.6306, 350.7807, 369.4692,
        269.4117, 273.474, 297.5968, 310.6316, 287.1726, 329.6076, 334.4818, 343.2199, 369.1417, 364.1236
    ];

    private static readonly double[] Days = [.. Enumerable.Range(0, 180).Select(i => (double)(i % 10))];
    private static readonly string[] Drivers = [.. Enumerable.Range(0, 180).Select(i => $"driver {i / 10}")];

    [Fact]
    public void Fit_WhenGroupsOnlyDifferInHeight_AgreesWithTheWorkedExample()
    {
        // the means of the groups are 2, 6 and 10, and each reading is 1 from its mean
        // within:  6 squares of 1, and 6 - 3 = 3 degrees of freedom, so the variance of the noise is 2
        // between: the means have a variance of 16. Noise makes 2 / 2 = 1 of that, so 15 is left for the groups
        var fit = MixedEffectsRegression.Fit(
            new Matrix<double>(6, 0), [1, 3, 5, 7, 9, 11], ["a", "a", "b", "b", "c", "c"], varyingSlopes: []);

        Assert.Equal(6, fit.Intercept, 1e-14);
        Assert.Equal(Math.Sqrt(2), fit.ResidualStandardDeviation, 1e-7);
        Assert.Equal(Math.Sqrt(15), fit.GroupStandardDeviationAt([]), 1e-7);

        // the ratio is 7.5, so a group goes 2 * 7.5 / (1 + 2 * 7.5) = 15/16 of the way from 6 to its own mean
        Assert.Equal(6 - 4 * 15 / 16.0, fit.Predict([], "a"), 1e-7);
        Assert.Equal(6, fit.Predict([], "b"), 1e-7);
        AssertClose([-1.25, 0.75, -1, 1, -0.75, 1.25], fit.Residuals, 1e-7);
        Assert.Equal(2, fit.DegreesOfFreedom);
        Assert.Equal(["a", "b", "c"], fit.Groups);
    }

    [Fact]
    public void Fit_WhenSlopesVary_AgreesWithThePaperOnLme4()
    {
        // Bates, Maechler, Bolker and Walker (2015), section 5.2: 24.74045, 5.92213, their covariance 9.604, 25.59182,
        // and 251.41 (6.82) and 10.47 (1.55) for the line
        var fit = MixedEffectsRegression.Fit(Days, Reaction, Drivers, varyingSlopes: [0]);

        Assert.Equal(251.41, fit.Intercept, 0.005);
        Assert.Equal(10.47, fit.Slopes[0], 0.005);
        Assert.Equal(1.55, fit.StandardErrorOfSlope(0), 0.005);
        Assert.Equal(25.59182, fit.ResidualStandardDeviation, 2e-5);
        Assert.Equal(24.74045, fit.GroupStandardDeviationAt(0), 2e-5);

        // on day 1 the lines vary by var(height) + 2 * cov(height, slope) + var(slope)
        Assert.Equal(612.090 + 2 * 9.604 + 35.072, Math.Pow(fit.GroupStandardDeviationAt(1), 2), 0.002);
        Assert.Equal(612.090 + 18 * 9.604 + 81 * 35.072, Math.Pow(fit.GroupStandardDeviationAt(9), 2), 0.05);
    }

    [Fact]
    public void Fit_WhenSlopesVary_AgreesWithThePublishedFitOfGrowingChildren()
    {
        // the distance in mm between two points of the skull, at 8, 10, 12 and 14 years, from Potthoff and Roy (1964)
        // Pinheiro and Bates, "lme and nlme", section 3: 2.32704 and the line 16.761 + 0.66019 * age
        double[] distances =
        [
            26, 25, 29, 31, 21.5, 22.5, 23, 26.5, 23, 22.5, 24, 27.5, 25.5, 27.5, 26.5, 27, 20, 23.5, 22.5, 26,
            24.5, 25.5, 27, 28.5, 22, 22, 24.5, 26.5, 24, 21.5, 24.5, 25.5, 23, 20.5, 31, 26, 27.5, 28, 31, 31.5,
            23, 23, 23.5, 25, 21.5, 23.5, 24, 28, 17, 24.5, 26, 29.5, 22.5, 25.5, 25.5, 26, 23, 24.5, 26, 30,
            22, 21.5, 23.5, 25, 21, 20, 21.5, 23, 21, 21.5, 24, 25.5, 20.5, 24, 24.5, 26, 23.5, 24.5, 25, 26.5,
            21.5, 23, 22.5, 23.5, 20, 21, 21, 22.5, 21.5, 22.5, 23, 25, 23, 23, 23.5, 24, 20, 21, 22, 21.5,
            16.5, 19, 19, 19.5, 24.5, 25, 28, 28
        ];
        double[] ages = [.. Enumerable.Range(0, 108).Select(i => 8.0 + 2 * (i % 4))];
        string[] children = [.. Enumerable.Range(0, 108).Select(i => $"child {i / 4}")];

        var fit = MixedEffectsRegression.Fit(ages, distances, children, varyingSlopes: [0]);

        Assert.Equal(16.761, fit.Intercept, 0.0005);
        Assert.Equal(0.66019, fit.Slopes[0], 0.000005);
        Assert.Equal(2.32704, fit.GroupStandardDeviationAt(0), 2e-5);
    }

    [Fact]
    public void Fit_WhenEachPatientIsMeasuredTwice_IsThePairedTTest()
    {
        double[] before = [142, 155, 138, 160, 149, 171, 133];
        double[] after = [135, 150, 139, 148, 144, 160, 131];
        double[] isAfter = [.. before.Select(_ => 0.0), .. after.Select(_ => 1.0)];
        string[] patients = [.. "ABCDEFGABCDEFG".Select(letter => $"{letter}")];

        var test = MixedEffectsRegression.Fit(isAfter, [.. before, .. after], patients, varyingSlopes: []).TestSlope(0);

        var expected = HypothesisTest.PairedT(after, before);
        Assert.Equal(expected.Statistic, test.Statistic, 1e-6);
        Assert.Equal(expected.PValue, test.PValue, 1e-7);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Fit_WhenOneGroupIsHuge_AgreesWithTheFormulaOfTheBooks(int seed)
    {
        // 200 readings of one group, 3 of ten others, and 1 of the last. The second input is the same in a whole group
        var random = new Random(seed);
        int[] sizes = [200, .. Enumerable.Repeat(3, 10), 1];
        int[] group = [.. sizes.SelectMany((size, j) => Enumerable.Repeat(j, size))];
        var noise = Normal.FromStandardDeviation(0, 1);
        var heights = noise.Sample(random, sizes.Length);
        var slopes = noise.Sample(random, sizes.Length);
        var levels = noise.Sample(random, sizes.Length);
        var x = Matrix<double>.Create(group.Length, 2, (i, j) => j == 0 ? noise.Sample(random) : levels[group[i]]);
        double[] y =
        [
            .. group.Select((g, i) => 5 + heights[g] + (1 + slopes[g]) * x[i, 0] + noise.Sample(random))
        ];

        var fit = MixedEffectsRegression.Fit(x, y, [.. group.Select(g => $"{g}")], varyingSlopes: [0]);

        // how the height and the slope vary, from the spread of the lines at three places
        double VarianceAt(double at) => Math.Pow(fit.GroupStandardDeviationAt([at, 0]), 2);
        var height = VarianceAt(0);
        var slope = (VarianceAt(1) + VarianceAt(-1)) / 2 - height;
        var together = (VarianceAt(1) - VarianceAt(-1)) / 4;
        var noiseVariance = Math.Pow(fit.ResidualStandardDeviation, 2);

        // the readings as one normal with a covariance V, and the line by generalised least squares
        var design = Matrix<double>.Create(y.Length, 3, (i, j) => j == 0 ? 1 : x[i, j - 1]);
        var (line, covariance, v, criterion) = Textbook(noiseVariance, height, together, slope);
        AssertClose([fit.Intercept, .. fit.Slopes], line, 1e-10);
        Assert.Equal(Math.Sqrt(covariance[1, 1]), fit.StandardErrorOfSlope(0), 1e-10);
        Assert.Equal(Math.Sqrt(covariance[2, 2]), fit.StandardErrorOfSlope(1), 1e-10);

        // the best guess for a group is its covariance with the readings, times V^-1 * (y - line)
        var weights = v.Solve(Vector<double>.From(y) - design * line);
        for (var g = 0; g < sizes.Length; g++)
        {
            double[] at = [0.7, levels[g]];
            var effect = group.Select((other, i) => other != g ? 0
                : (height + together * (0.7 + x[i, 0]) + slope * 0.7 * x[i, 0]) * weights[i]).Sum();
            Assert.Equal(effect, fit.Predict(at, $"{g}") - fit.Predict(at), 1e-9);
        }

        // nothing near these variances is more likely. A height and a slope cannot vary together by more than
        // root(var(height) * var(slope))
        foreach (var factor in new[] { 0.98, 1.02 })
        {
            CheckIsWorse(noiseVariance * factor, height, together, slope);
            CheckIsWorse(noiseVariance, height * factor, together, slope);
            CheckIsWorse(noiseVariance, height, together * factor, slope);
            CheckIsWorse(noiseVariance, height, together, slope * factor);
        }

        void CheckIsWorse(double noiseVariance, double height, double together, double slope)
        {
            if (together * together > height * slope) return;

            Assert.True(Textbook(noiseVariance, height, together, slope).Criterion > criterion);
        }

        (Vector<double> Line, Matrix<double> Covariance, Cholesky<double> V, double Criterion) Textbook(
            double noiseVariance, double height, double together, double slope)
        {
            var v = Cholesky<double>.Factorize(Matrix<double>.CreateSymmetric(y.Length, (i, j) =>
                (i == j ? noiseVariance : 0) + (group[i] != group[j] ? 0
                    : height + together * (x[i, 0] + x[j, 0]) + slope * x[i, 0] * x[j, 0])));
            var scaled = v.SolveLower(design);
            var gram = Cholesky<double>.Factorize(scaled.Transpose() * scaled);
            var line = gram.Solve(scaled.Transpose() * v.SolveLower(Vector<double>.From(y)));
            var misses = v.SolveLower(Vector<double>.From(y) - design * line);

            return (line, gram.Inverse(), v, v.LogDeterminant + gram.LogDeterminant + misses.SquaredNorm);
        }
    }

    [Fact]
    public void Fit_WhenThereAreTwoLowestPoints_FindsTheLower()
    {
        // three groups of 50 say that groups are the same, and four pairs, 3 apart, that they differ
        // every reading is 1 above or below the mean of its group
        double[] means = [0, 0, 0, 1.5, -1.5, 1.5, -1.5];
        int[] sizes = [50, 50, 50, 2, 2, 2, 2];
        double[] y =
        [
            .. means.SelectMany((mean, j) =>
                Enumerable.Range(0, sizes[j]).Select(i => i % 2 == 0 ? mean + 1 : mean - 1))
        ];
        string[] groups = [.. sizes.SelectMany((size, j) => Enumerable.Repeat($"{j}", size))];

        // -2 * log likelihood for one height each, where a group of n weighs n / (1 + n * ratio)
        double Criterion(double ratio)
        {
            double[] weights = [.. sizes.Select(n => n / (1 + n * ratio))];
            var center = weights.Zip(means, (w, mean) => w * mean).Sum() / weights.Sum();
            var squares = 158 + weights.Zip(means, (w, mean) => w * Math.Pow(mean - center, 2)).Sum();

            return sizes.Sum(n => Math.Log(1 + n * ratio)) + Math.Log(weights.Sum()) + 157 * Math.Log(squares);
        }

        // it rises from 0, comes down to a second lowest point near 0.55, and that one is higher by 1.5
        Assert.True(Criterion(0.05) > Criterion(0.55) && Criterion(2) > Criterion(0.55));
        Assert.Equal(1.5, Criterion(0.55) - Criterion(0), 0.1);

        var fit = MixedEffectsRegression.Fit(new Matrix<double>(158, 0), y, groups, varyingSlopes: []);

        Assert.Equal(0, fit.GroupStandardDeviationAt([]));
    }

    [Fact]
    public void Fit_WhenSlopesVaryAndThereAreTwoLowestPoints_FindsTheLower()
    {
        // eight groups of three. A search from heights and slopes that vary alike can end at a noise of 0.529, which is
        // less likely: 44.163 against 43.390 in -2 * log likelihood
        CheckIsTheBestOfManySearches(
            [
                -1, 0, -2.2, 1.2, -0.9, 0.3, -0.1, -2, -1, -2.5, -4.8, -3.4,
                -2.1, -2.8, -1.4, -1.2, 1.4, 1.6, 0.9, 1, -1.4, -4.1, -4, -2.9
            ],
            [
                1.1, 1.8, 1.7, 0.8, -0.9, -0.6, -1.2, -0.1, -0.9, -1.4, 0.5, -0.5,
                -1.6, -2.3, 1.5, 1.3, 1, 0.6, 0.5, -0.1, 2.1, 8.3, 8.6, 7.4
            ],
            slope: -0.16958, standardError: 0.29893, noise: 0.93478);
    }

    [Fact]
    public void Fit_WhenAllLinesAreLikelyToMeetInOnePoint_FindsThatPlace()
    {
        // only a search that starts from such lines gets here. Another place is hardly less likely, with 57.88 against
        // 57.80, but its error is twice as large
        CheckIsTheBestOfManySearches(
            [
                2.4, 3, 1.6, 2.3, 2.2, 1.9, 7.8, 6, 5.3, -1.6, -3.3, -3.9,
                -4.6, -3.2, -3.7, 2.9, 2.2, 3.3, -6.7, -7.8, -7, -4.1, -2.9, -3.5
            ],
            [
                0.5, 5.2, 2.4, -1.8, -1.3, 0.3, 3.2, 2.9, 1.8, -2.7, -3.9, -3.6,
                5.8, 4.5, 6.1, 0.7, -0.4, 2.5, -2.9, -2.9, -1.8, -8.1, -6.4, -4.4
            ],
            slope: 0.45302, standardError: 0.19470, noise: 1.26200);
    }

    [Fact]
    public void Fit_WhenALessLikelyRatioLeadsToTheLowestPoint_FindsIt()
    {
        // from the best ratio alone the search ends 0.9 higher, with an error of half the size
        CheckIsTheBestOfManySearches(
            [
                2.3, 1.9, 2.2, -3.4, -2.5, -0.6, 0.7, -0.9, -0.4, -0.4, 3.2, 3.5,
                0.6, 1.5, 4, 0.1, 0.8, -1, -0.4, -1.1, 1.6, -2.4, -2, -0.7
            ],
            [
                2.1, 1.4, 2.3, -2.4, -0.4, 2.5, -2.8, 1.6, 1.7, -2.5, 1.9, 1,
                -0.5, 0.7, -0.9, 0.8, 2.3, 0.4, 2, 3.4, 0.1, -1.7, -0.1, 0
            ],
            slope: 0.07745, standardError: 0.48582, noise: 0.81453);
    }

    /// <summary>
    /// For groups of three. The expected values are the best of 60 searches from random places in Python with NumPy,
    /// with the readings as one normal.
    /// </summary>
    private static void CheckIsTheBestOfManySearches(
        double[] x, double[] y, double slope, double standardError, double noise)
    {
        var fit = MixedEffectsRegression.Fit(x, y, [.. x.Select((_, i) => $"{i / 3}")], varyingSlopes: [0]);

        Assert.Equal(slope, fit.Slopes[0], 1e-5);
        Assert.Equal(standardError, fit.StandardErrorOfSlope(0), 1e-5);
        Assert.Equal(noise, fit.ResidualStandardDeviation, 1e-5);
    }

    [Fact]
    public void Fit_WhenManyCovariancesAreEquallyLikely_StillEnds()
    {
        // the lines of the groups are likely to cross at one point, where the search can go round in a circle
        double[] x =
        [
            -2.2, -1.9, -3.8, -3.1, -1.1, -2.8, -5.4, -3.8, -3.7, -0.9, 0.1, -0.8,
            -1.8, -1, -3.1, 6.6, 4.5, 5.3, 1.9, 2.4, 0.8, 0.4, 0.6, 0.9
        ];
        double[] y =
        [
            -3.7, -0.6, -1.7, -1.2, 0.3, -2.5, 13.8, 7.3, 8.1, 1.4, -2.2, -0.3,
            -0.7, -1.4, 0.7, 1.8, 2.7, 1.4, 1.1, 0.2, 0.4, -0.4, -1.6, -2.6
        ];

        var fit = MixedEffectsRegression.Fit(x, y, [.. x.Select((_, i) => $"{i / 3}")], varyingSlopes: [0]);

        // the best of 40 searches in Python with NumPy
        Assert.Equal(-0.47888, fit.Slopes[0], 1e-5);
        Assert.Equal(0.48461, fit.StandardErrorOfSlope(0), 1e-5);
    }

    [Fact]
    public void Fit_WhenGroupsDoNotDiffer_IsTheLineThroughAllReadings()
    {
        // the groups have the same mean at the same x
        double[] x = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
        double[] y = [1, 3, 4, 2, 2, 4, 1.5, 2, 4.5, 1, 2.5, 4.5];
        string[] groups = [.. x.Select((_, i) => $"{i / 3}")];

        var fit = MixedEffectsRegression.Fit(x, y, groups, varyingSlopes: []);

        var line = LinearRegression.Fit(x, y);
        Assert.Equal(0, fit.GroupStandardDeviationAt(1));
        Assert.Equal(line.Slopes[0], fit.Slopes[0], 1e-14);
        Assert.Equal(line.StandardErrorOfSlope(0), fit.StandardErrorOfSlope(0), 1e-14);
        Assert.Equal(fit.Predict(2), fit.Predict(2, "3"));
    }

    [Fact]
    public void Fit_WhenReadingsComeInAnotherOrder_GivesTheSame()
    {
        int[] order = [.. Enumerable.Range(0, 180)];
        new Random(1).Shuffle(order);
        var expected = MixedEffectsRegression.Fit(Days, Reaction, Drivers, varyingSlopes: [0]);

        var fit = MixedEffectsRegression.Fit(
            [.. order.Select(i => Days[i])],
            [.. order.Select(i => Reaction[i])],
            [.. order.Select(i => Drivers[i])],
            varyingSlopes: [0]);

        Assert.Equal(expected.Slopes[0], fit.Slopes[0], 1e-9);
        Assert.Equal(expected.StandardErrorOfSlope(0), fit.StandardErrorOfSlope(0), 1e-5);
        Assert.Equal(expected.Predict(9, "driver 4"), fit.Predict(9, "driver 4"), 1e-4);
        AssertClose([.. order.Select(i => expected.Residuals[i])], fit.Residuals, 1e-4);
    }

    [Theory]
    [InlineData(1000, 1e-6, true)]
    [InlineData(1000, 1e-6, false)]
    [InlineData(1e-9, 1e9, true)]
    [InlineData(1e-9, 1e9, false)]
    [InlineData(1e100, 1e-100, true)]
    [InlineData(1e100, 1e-100, false)]
    [InlineData(1e-100, 1e100, true)]
    [InlineData(1e-100, 1e100, false)]
    public void Fit_WhenTheUnitsChange_ChangesOnlyTheUnits(double unitOfX, double unitOfY, bool letSlopesVary)
    {
        int[] varying = letSlopesVary ? [0] : [];
        var expected = MixedEffectsRegression.Fit(Days, Reaction, Drivers, varying);

        var fit = MixedEffectsRegression.Fit(
            [.. Days.Select(day => day * unitOfX)],
            [.. Reaction.Select(y => y * unitOfY)],
            Drivers,
            varying);

        Assert.Equal(1, fit.Slopes[0] * unitOfX / unitOfY / expected.Slopes[0], 1e-10);
        Assert.Equal(1, fit.StandardErrorOfSlope(0) * unitOfX / unitOfY / expected.StandardErrorOfSlope(0), 1e-6);
        Assert.Equal(1, fit.ResidualStandardDeviation / unitOfY / expected.ResidualStandardDeviation, 1e-6);
        Assert.Equal(1, fit.Residuals[7] / unitOfY / expected.Residuals[7], 1e-5);
        Assert.Equal(
            1, fit.PredictionIntervalAt(0, "driver 1", 0.9).Lower / unitOfY
                / expected.PredictionIntervalAt(0, "driver 1", 0.9).Lower, 1e-6);
        Assert.Equal(
            1, fit.GroupStandardDeviationAt(9 * unitOfX) / unitOfY / expected.GroupStandardDeviationAt(9), 1e-6);
    }

    [Fact]
    public void Fit_WhenInputsAreYearsAndTheirSquares_KeepsTheDigits()
    {
        // the same curve, counted from 2015 and from 0. With x = t - 2015, a + b * x + c * x^2 has the same c, and
        // the slope b - 2 * 2015 * c for t
        double[] years = [.. Days.Select(day => 2011 + day)];
        var small = MixedEffectsRegression.Fit(
            Matrix<double>.FromColumns([.. years.Select(t => t - 2015)], [.. years.Select(t => Math.Pow(t - 2015, 2))]),
            Reaction, Drivers, varyingSlopes: []);

        var fit = MixedEffectsRegression.Fit(
            Matrix<double>.FromColumns(years, [.. years.Select(t => t * t)]), Reaction, Drivers, varyingSlopes: []);

        Assert.Equal(1, fit.Slopes[1] / small.Slopes[1], 1e-7);
        Assert.Equal(1, fit.Slopes[0] / (small.Slopes[0] - 2 * 2015 * small.Slopes[1]), 1e-7);
        Assert.Equal(small.Predict([0, 0]), fit.Predict([2015, 2015 * 2015]), 1e-6);
    }

    [Theory]
    [InlineData(1e-3)]
    [InlineData(1e-6)]
    [InlineData(1e-9)]
    [InlineData(1e-12)]
    public void Fit_WhenReadingsHardlyScatter_StillFindsHowFarApartTheGroupsAre(double error)
    {
        // five weights in g, each read twice, with the balance once too high and once too low by the same error
        // the means are the weights, and noise gives them a variance of error^2, which is all that groups lose
        double[] weights = [-1, 1.5, 0.25, -1.25, 2];
        double[] y = [.. weights.SelectMany(w => new[] { w - error, w + error })];
        string[] names = [.. y.Select((_, i) => $"{i / 2}")];

        var fit = MixedEffectsRegression.Fit(new Matrix<double>(10, 0), y, names, varyingSlopes: []);

        var spread = Math.Sqrt(weights.SampleVariance() - error * error);
        Assert.Equal(1, fit.GroupStandardDeviationAt([]) / spread, 1e-6);
        Assert.Equal(1, fit.ResidualStandardDeviation / (Math.Sqrt(2) * error), 1e-3);
    }

    [Fact]
    public void DegreesOfFreedom_CountTheGroupsAndNotTheReadings()
    {
        // 18 drivers, less 1, and less 1 for the slope that varies
        Assert.Equal(17, MixedEffectsRegression.Fit(Days, Reaction, Drivers, varyingSlopes: []).DegreesOfFreedom);
        Assert.Equal(16, MixedEffectsRegression.Fit(Days, Reaction, Drivers, varyingSlopes: [0]).DegreesOfFreedom);

        // and less 1 for an input that is the same on all days of a driver
        var x = Matrix<double>.Create(180, 2, (i, j) => j == 0 ? Days[i] : i / 10 % 2);
        Assert.Equal(15, MixedEffectsRegression.Fit(x, Reaction, Drivers, varyingSlopes: [0]).DegreesOfFreedom);

        // of these six groups only one has a second reading, so one reading is left to show the noise
        var fit = MixedEffectsRegression.Fit(
            new Matrix<double>(7, 0), [1, 2, 4, 3, 6, 5, 7], ["a", "b", "c", "d", "e", "f", "f"], varyingSlopes: []);
        Assert.Equal(1, fit.DegreesOfFreedom);
    }

    [Fact]
    public void ConfidenceIntervalForSlope_UsesTheGroups()
    {
        var fit = MixedEffectsRegression.Fit(Days, Reaction, Drivers, varyingSlopes: [0]);

        // 2.120 is the 97.5% point of Student's t with 16 degrees of freedom, from a printed table
        var interval = fit.ConfidenceIntervalForSlope(0, 0.95);
        Assert.Equal(fit.Slopes[0] - 2.120 * fit.StandardErrorOfSlope(0), interval.Lower, 0.001);
        Assert.Equal(fit.Slopes[0] + 2.120 * fit.StandardErrorOfSlope(0), interval.Upper, 0.001);

        fit.Slopes[0] = 0;
        Assert.Equal(interval, fit.ConfidenceIntervalForSlope(0, 0.95));
        Assert.True(fit.TestSlope(0).PValue < 1e-5);
    }

    [Fact]
    public void TestGroups_WhenGroupsOnlyDifferInHeight_IsOneWayAnova()
    {
        // between the groups 2 * (16 + 0 + 16) / 2 = 32, and within them 6 / 3 = 2
        var test = MixedEffectsRegression.Fit(
            new Matrix<double>(6, 0), [1, 3, 5, 7, 9, 11], ["a", "a", "b", "b", "c", "c"], varyingSlopes: [])
            .TestGroups();

        Assert.Equal(16, test.Statistic, 1e-12);
        Assert.Equal(HypothesisTest.OneWayAnova([[1, 3], [5, 7], [9, 11]]).PValue, test.PValue, 1e-14);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Tests_WhenGivenTheDrivers_AgreeWithAColumnForEachDriver(bool letSlopesVary)
    {
        // least squares with a height for each driver but the first, and then with a slope for each as well
        var heights = Matrix<double>.Create(180, 18, (i, j) => j == 0 ? Days[i] : i / 10 == j ? 1 : 0);
        var slopes = Matrix<double>.Create(
            180, 35, (i, j) => j < 18 ? heights[i, j] : i / 10 == j - 17 ? Days[i] : 0);

        var fit = MixedEffectsRegression.Fit(Days, Reaction, Drivers, letSlopesVary ? [0] : []);

        var groups = letSlopesVary
            ? LinearRegression.Fit(slopes, Reaction).TestSlopes(1..)
            : LinearRegression.Fit(heights, Reaction).TestSlopes(1..);
        Assert.Equal(groups.Statistic, fit.TestGroups().Statistic, 1e-9);
        Assert.Equal(1, fit.TestGroups().PValue / groups.PValue, 1e-6);

        var slope = LinearRegression.Fit(slopes, Reaction).TestSlopes(18..);
        Assert.Equal(slope.Statistic, fit.TestVaryingSlopes(0).Statistic, 1e-9);
        Assert.Equal(1, fit.TestVaryingSlopes(0).PValue / slope.PValue, 1e-6);
    }

    [Fact]
    public void TestVaryingSlopes_WhenNoGroupCanShowASlope_SaysWhy()
    {
        // two readings in each group, so a line of its own leaves nothing for the noise
        double[] x = [0, 1, 0, 1, 0, 1, 0, 1];
        double[] y = [1, 2, 4, 3, 5, 7, 6, 9];
        string[] groups = [.. "aabbccdd".Select(c => $"{c}")];
        var error = Assert.Throws<CalculationException>(
            () => MixedEffectsRegression.Fit(x, y, groups, varyingSlopes: []).TestVaryingSlopes(0));
        Assert.Contains("Too few groups have enough readings", error.Message);

        double[] same = [1, 1, 2, 2, 4, 4, 3, 3];
        AssertThrows("Input 0 is the same for every reading of a group",
            () => MixedEffectsRegression.Fit(same, y, groups, varyingSlopes: []).TestVaryingSlopes(0));
    }

    [Fact]
    public void PredictionIntervalAt_WhenGroupsOnlyDifferInHeight_AgreesWithTheWorkedExample()
    {
        var fit = MixedEffectsRegression.Fit(
            new Matrix<double>(6, 0), [1, 3, 5, 7, 9, 11], ["a", "a", "b", "b", "c", "c"], varyingSlopes: []);

        // the noise has a variance of 2, the groups 15, and the mean of three groups (15 + 2 / 2) / 3 = 16/3
        // the middle half of Student's t with 2 degrees of freedom ends at root(2/3)
        var reach = Math.Sqrt(2 / 3.0);
        var newGroup = fit.PredictionIntervalAt([], 0.5);
        Assert.Equal(6 - reach * Math.Sqrt(2 + 15 + 16 / 3.0), newGroup.Lower, 1e-6);
        Assert.Equal(6 + reach * Math.Sqrt(2 + 15 + 16 / 3.0), newGroup.Upper, 1e-6);

        // for a group that was measured, 15/16 of its variance is known, and 1/16 of the error of the mean is left
        var known = fit.PredictionIntervalAt([], "a", 0.5);
        var deviation = Math.Sqrt(2 + 15 / 16.0 + 16 / 3.0 / 256);
        Assert.Equal(2.25 - reach * deviation, known.Lower, 1e-6);
        Assert.Equal(2.25 + reach * deviation, known.Upper, 1e-6);
        Assert.Equal(0.5, known.Probability);
    }

    [Fact]
    public void PredictionIntervalAt_WhenSlopesVary_IsWiderForANewGroup()
    {
        // worked out separately in Python with NumPy, from the mixed model equations of the books
        var fit = MixedEffectsRegression.Fit(Days, Reaction, Drivers, varyingSlopes: [0]);

        var known = fit.PredictionIntervalAt(9, "driver 0", 0.95);
        var newDriver = fit.PredictionIntervalAt(9, 0.95);

        Assert.Equal(368.965, known.Lower, 0.01);
        Assert.Equal(492.355, known.Upper, 0.01);
        Assert.Equal(203.487, newDriver.Lower, 0.01);
        Assert.Equal(487.735, newDriver.Upper, 0.01);
        Assert.Throws<ArgumentOutOfRangeException>("probability", () => fit.PredictionIntervalAt(9, 95));
    }

    [Fact]
    public void Fit_WhenThereAreTooFewGroups_SaysHowMany()
    {
        double[] x = [0, 1, 2, 0, 1, 2, 0, 1, 2];
        double[] y = [1, 2, 4, 2, 3, 3, 1, 4, 5];
        string[] groups = ["a", "a", "a", "b", "b", "b", "c", "c", "c"];
        var withSame = Matrix<double>.Create(9, 2, (i, j) => j == 0 ? x[i] : i / 3 == 1 ? 1 : 0);

        AssertThrows("There are 2 groups, but at least 3 are required",
            () => MixedEffectsRegression.Fit(x[..6], y[..6], groups[..6], varyingSlopes: []));
        AssertThrows("There are 3 groups, but at least 4 are required",
            () => MixedEffectsRegression.Fit(x, y, groups, varyingSlopes: [0]));
        AssertThrows("There are 3 groups, but at least 4 are required",
            () => MixedEffectsRegression.Fit(withSame, y, groups, varyingSlopes: []));
        MixedEffectsRegression.Fit(x, y, groups, varyingSlopes: []);
    }

    [Fact]
    public void Fit_WhenNoReadingsAreLeftToShowTheNoise_Throws()
    {
        double[] x = [0, 1, 0, 1, 0, 1, 0, 1];
        double[] y = [1, 2, 4, 3, 5, 7, 6, 9];

        // one reading in each group, and then two, which any line of a group goes through
        AssertThrows("too few readings to tell the noise",
            () => MixedEffectsRegression.Fit(x, y, [.. "abcdefgh".Select(c => $"{c}")], varyingSlopes: []));
        AssertThrows("too few readings to tell the noise",
            () => MixedEffectsRegression.Fit(x, y, [.. "aabbccdd".Select(c => $"{c}")], varyingSlopes: [0]));
    }

    [Fact]
    public void Fit_WhenEveryReadingIsOnTheLineOfItsGroup_Throws()
    {
        double[] x = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
        double[] y = [.. x.Select((at, i) => 0.1 * (i / 3) + 0.7 * at)];

        var error = Assert.Throws<CalculationException>(() => MixedEffectsRegression.Fit(
            x, y, [.. x.Select((_, i) => $"{i / 3}")], varyingSlopes: [0]));

        Assert.Contains("no noise to compare with", error.Message);
    }

    [Fact]
    public void Fit_WhenArgumentsAreWrong_NamesTheProblem()
    {
        double[] x = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
        double[] y = [1, 3, 4, 2, 2, 4, 1.5, 2, 4.5, 1, 2.5, 4.5];
        string[] groups = [.. x.Select((_, i) => $"group {i / 3}")];
        var same = Matrix<double>.Create(12, 2, (i, j) => j == 0 ? x[i] : i / 3);

        AssertThrows("y has 12 values, but groups has 3", () => Fit(x, y, groups[..3], []));
        AssertThrows("x has 11 points, but y has 12 values", () => Fit(x[1..], y, groups, []));
        AssertThrows("groups[2] is missing", () => Fit(x, y, [.. groups[..2], " ", .. groups[3..]], []));
        AssertThrows("'group 0' and 'Group 0', which differ only in capitals",
            () => Fit(x, y, [.. groups[..2], "Group 0", .. groups[3..]], []));
        AssertThrows("x[1] is NaN", () => Fit([0, double.NaN, .. x[2..]], y, groups, []));
        AssertThrows("y[1] is NaN", () => Fit(x, [0, double.NaN, .. y[2..]], groups, []));
        AssertThrows("varyingSlopes[0] is 1, but the number of inputs is 1", () => Fit(x, y, groups, [1]));
        AssertThrows("varyingSlopes has input 0 twice", () => Fit(x, y, groups, [0, 0]));
        AssertThrows("Input 1 is the same for every reading of a group",
            () => MixedEffectsRegression.Fit(same, y, groups, varyingSlopes: [1]));
        Assert.Throws<CalculationException>(() => Fit(new double[12], y, groups, []));

        var fit = Fit(x, y, groups, []);
        AssertThrows("no group 'group 9'. For a new one, leave the group out", () => fit.Predict(1, "group 9"));
        AssertThrows("the number of inputs is 1", () => fit.Predict([1, 2]));
        AssertThrows("The number of inputs is 1", () => fit.StandardErrorOfSlope(1));

        static MixedEffectsRegression Fit(double[] x, double[] y, string[] groups, int[] varyingSlopes) =>
            MixedEffectsRegression.Fit(x, y, groups, varyingSlopes);
    }

    private static void AssertThrows(string message, Action action) =>
        Assert.Contains(message, Assert.ThrowsAny<ArgumentException>(action).Message);
}
