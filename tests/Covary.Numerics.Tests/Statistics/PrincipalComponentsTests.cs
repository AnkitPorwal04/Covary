using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class PrincipalComponentsTests
{
    // the first four flowers of each kind in Fisher's iris data: the length and width of the sepal and the petal, in cm
    private static readonly Matrix<double> Flowers = Matrix<double>.From([
        [5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2], [4.7, 3.2, 1.3, 0.2], [4.6, 3.1, 1.5, 0.2],
        [7.0, 3.2, 4.7, 1.4], [6.4, 3.2, 4.5, 1.5], [6.9, 3.1, 4.9, 1.5], [5.5, 2.3, 4.0, 1.3],
        [6.3, 3.3, 6.0, 2.5], [5.8, 2.7, 5.1, 1.9], [7.1, 3.0, 5.9, 2.1], [6.3, 2.9, 5.6, 1.8]
    ]);

    [Fact]
    public void Fit_WhenPointsFollowADiagonal_MatchesHandWorking()
    {
        // from their mean (3, 4) the points are (2, 1), (-2, -1), (1, 2) and (-1, -2)
        // along [1, 1] / root(2) they are at 3, -3, 3, -3, and along [1, -1] / root(2) at 1, -1, -1, 1, all over
        // root(2). The squares add up to 18 and 2, which are 0.9 and 0.1 of the total
        var points = Matrix<double>.From([[5, 5], [1, 3], [4, 6], [2, 2]]);
        var components = PrincipalComponents.Fit(points, standardize: false);
        var half = Math.Sqrt(0.5);

        AssertClose([0.9, 0.1], components.ProportionOfVariance, 1e-15);
        AssertClose(Matrix<double>.From([[half, half], [half, -half]]), components.Directions, 1e-15);

        var scores = components.Scores(points, components: 1);
        AssertClose(Matrix<double>.From([[3 * half], [-3 * half], [3 * half], [-3 * half]]), scores, 1e-14);

        // each point moves to the closest place on the diagonal through the mean
        var closest = Matrix<double>.From([[4.5, 5.5], [1.5, 2.5], [4.5, 5.5], [1.5, 2.5]]);
        AssertClose(closest, components.Reconstruct(scores), 1e-14);
    }

    [Fact]
    public void Fit_WhenTableIsFlowers_AgreesWithScikitLearn()
    {
        // sklearn.decomposition.PCA, on the table and on (table - mean) / std(ddof=1)
        var asMeasured = PrincipalComponents.Fit(Flowers, standardize: false);
        AssertClose(
            [0.9441369229928362, 0.04171135305859172, 0.012890041856674925, 0.0012616820918972286],
            asMeasured.ProportionOfVariance,
            1e-14);
        AssertClose(
            [0.3695231313128861, -0.029350359597666742, 0.8540045366435175, 0.3650581641444276],
            asMeasured.Directions.Column(0),
            1e-14);

        var standardized = PrincipalComponents.Fit(Flowers, standardize: true);
        AssertClose(
            [0.7043267318721913, 0.2520535329924823, 0.042359214298676985, 0.0012605208366492922],
            standardized.ProportionOfVariance,
            1e-14);

        // the first flower, and the ninth
        var scores = standardized.Scores(Flowers, components: 2);
        AssertClose([-2.1699236015934265, 1.2061788822879376], Vector<double>.From(scores.Row(0)), 1e-13);
        AssertClose([1.6754759969310786, 0.910045549819707], Vector<double>.From(scores.Row(8)), 1e-13);
    }

    [Fact]
    public void Fit_WhenAColumnChangesItsUnits_OnlyMattersIfNotStandardized()
    {
        // the sepal width in micrometres
        var mixed = Matrix<double>.Create(12, 4, (i, j) => Flowers[i, j] * (j == 1 ? 10_000 : 1));

        var expected = PrincipalComponents.Fit(Flowers, standardize: true);
        var standardized = PrincipalComponents.Fit(mixed, standardize: true);
        AssertClose(expected.Directions, standardized.Directions, 1e-13);
        AssertClose(expected.ProportionOfVariance.AsSpan(), standardized.ProportionOfVariance, 1e-14);

        // without it, the width alone decides the first direction
        var asMeasured = PrincipalComponents.Fit(mixed, standardize: false);
        AssertClose([0, 1, 0, 0], asMeasured.Directions.Column(0), 1e-3);
        Assert.True(asMeasured.ProportionOfVariance[0] > 0.999_999);
    }

    [Theory]
    [InlineData(500, 12, true)]
    [InlineData(500, 12, false)]
    [InlineData(6, 9, true)]
    [InlineData(2, 5, false)]
    public void Fit_WhenTableIsRandom_KeepsEveryRowAndGivesUncorrelatedScores(int rows, int columns, bool standardize)
    {
        var random = new Random(1);
        var x = Matrix<double>.Create(rows, columns, (_, j) => 100 * j + (j + 1) * random.NextDouble());
        var fit = PrincipalComponents.Fit(x, standardize);
        var count = Math.Min(rows, columns);
        var scores = fit.Scores(x, count);

        AssertClose(x, fit.Reconstruct(scores), 1e-11);
        AssertClose(Matrix<double>.Identity(count), fit.Directions.Transpose() * fit.Directions, 1e-13);
        Assert.Equal(1, fit.ProportionOfVariance.AsSpan().ToArray().Sum(), 1e-14);

        // sum_i(score_ik * score_il) is 0 for two components, and in the ratio of their proportions for one
        var products = scores.Transpose() * scores;
        var expected = Matrix<double>.Create(count, count, (k, l) => k == l ? fit.ProportionOfVariance[k] : 0);
        AssertClose(expected, products / products.Trace(), 1e-13);
    }

    [Fact]
    public void Fit_WhenOneDirectionHardlyVaries_StillMeasuresIt()
    {
        // 1 along [1, 1] and 1e-9 along [1, -1], so the shares are 1 and 1e-18. The covariance matrix has entries of
        // 1 + 1e-18 and 1 - 1e-18, which are both 1 as a double
        const double e = 1e-9;
        var x = Matrix<double>.From([[1, 1], [-1, -1], [e, -e], [-e, e]]);

        Assert.Equal(1e-18, PrincipalComponents.Fit(x, standardize: false).ProportionOfVariance[1], 1e-24);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Fit_WhenColumnsAreConstantOrRepeated_GivesThemNoVarianceOfTheirOwn(bool standardize)
    {
        // the second column repeats the first, and the last is always 0.1
        var x = Matrix<double>.From([[1, 1, 3, 0.1], [2, 2, 1, 0.1], [4, 4, 2, 0.1], [7, 7, 5, 0.1], [8, 8, 9, 0.1]]);
        var fit = PrincipalComponents.Fit(x, standardize);

        Assert.True(fit.ProportionOfVariance[1] > 0.01);
        AssertClose([0, 0], fit.ProportionOfVariance[2..], 1e-30);
        for (var k = 0; k < 2; k++)
        {
            Assert.Equal(fit.Directions[0, k], fit.Directions[1, k], 1e-14);
            Assert.Equal(0, fit.Directions[3, k]);
        }

        AssertClose(x, fit.Reconstruct(fit.Scores(x, components: 2)), 1e-13);
    }

    [Fact]
    public void Fit_WhenRowsAreInAnotherOrder_GivesTheSameDirections()
    {
        var reversed = Matrix<double>.Create(12, 4, (i, j) => Flowers[11 - i, j]);

        AssertClose(
            PrincipalComponents.Fit(Flowers, standardize: true).Directions,
            PrincipalComponents.Fit(reversed, standardize: true).Directions,
            1e-13);
    }

    [Fact]
    public void Scores_WhenRowsAreNew_MeasuresThemFromTheFittedMean()
    {
        // a new point at the old mean, and one a step of root(2) along the diagonal
        var points = Matrix<double>.From([[5, 5], [1, 3], [4, 6], [2, 2]]);
        var components = PrincipalComponents.Fit(points, standardize: false);

        var scores = components.Scores(Matrix<double>.From([[3, 4], [4, 5]]), components: 2);

        AssertClose(Matrix<double>.From([[0, 0], [Math.Sqrt(2), 0]]), scores, 1e-15);
    }

    [Fact]
    public void Scores_WhenDirectionsAreChangedByTheCaller_StayTheSame()
    {
        var components = PrincipalComponents.Fit(Flowers, standardize: true);
        var before = components.Scores(Flowers, components: 1);

        components.Directions[0, 0] = 100;

        AssertClose(before, components.Scores(Flowers, components: 1), 0);
    }

    [Fact]
    public void Fit_WhenThereIsNoVariance_ThrowsCalculationException()
    {
        // 0.1 + 0.2 is 0.30000000000000004, so the second column differs only by rounding
        var same = Matrix<double>.From([[5, 0.1 + 0.2], [5, 0.3], [5, 0.3]]);

        Assert.Throws<CalculationException>(() => PrincipalComponents.Fit(same, standardize: true));
        Assert.Throws<CalculationException>(() => PrincipalComponents.Fit(same, standardize: false));
    }

    [Fact]
    public void Methods_WhenTheTableIsNotUsable_NameTheProblem()
    {
        var oneRow = Matrix<double>.From([[1, 2]]);
        var missing = Matrix<double>.From([[1, 2], [3, double.NaN]]);
        Assert.Throws<ArgumentException>("x", () => PrincipalComponents.Fit(oneRow, standardize: true));
        var error = Assert.Throws<ArgumentException>("x", () => PrincipalComponents.Fit(missing, standardize: true));
        Assert.Contains("Entry (1, 1) is NaN", error.Message);

        var fit = PrincipalComponents.Fit(Flowers, standardize: true);
        Assert.Throws<ArgumentException>("x", () => fit.Scores(oneRow, components: 1));
        Assert.Throws<ArgumentOutOfRangeException>("components", () => fit.Scores(Flowers, components: 0));
        Assert.Throws<ArgumentOutOfRangeException>("components", () => fit.Scores(Flowers, components: 5));
        Assert.Throws<ArgumentException>("scores", () => fit.Reconstruct(new Matrix<double>(1, 5)));
    }
}
