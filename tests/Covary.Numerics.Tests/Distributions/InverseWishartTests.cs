using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Distributions;

public class InverseWishartTests
{
    private static readonly Matrix<double> Scale = Matrix<double>.From([[4, 2, 0], [2, 10, 3], [0, 3, 5]]);

    [Fact]
    public void Members_WhenTheScaleIsTheIdentity_MatchHandWorkedValues()
    {
        var inverse = new InverseWishart(5, Matrix<double>.Identity(2));

        // at the identity x and x^-1 are the same, so this is the density of a Wishart:
        // exp(-1) / (2^5 * g), where g = root(pi) * gamma(5/2) * gamma(2) = 3/4 * pi
        Assert.Equal(-1 - Math.Log(24 * Math.PI), inverse.LogDensity(Matrix<double>.Identity(2)), 1e-14);
        AssertRows(inverse.Mean, [0.5, 0], [0, 0.5]);
    }

    [Fact]
    public void Mean_WhenThereAreFewDegreesOfFreedom_IsInfiniteOrNaN()
    {
        var inverse = new InverseWishart(2.5, Matrix<double>.Identity(2));

        AssertRows(
            inverse.Mean, [double.PositiveInfinity, double.NaN], [double.NaN, double.PositiveInfinity]);
    }

    [Fact]
    public void LogDensity_WhenComparedWithHighPrecisionValues_Agrees()
    {
        // from mpmath, to 60 digits. SciPy agrees on the first two
        var x = Matrix<double>.From([[9, 1, 2], [1, 30, -4], [2, -4, 20]]);
        Assert.Equal(-33.1570472200365105, new InverseWishart(2.001, Scale).LogDensity(x), 1e-13);
        Assert.Equal(-35.3797918157991044, new InverseWishart(5.5, Scale).LogDensity(x), 1e-13);

        var many = Math.Pow(2, 20);
        Assert.Equal(108.273510832126398, new InverseWishart(many, Scale).LogDensity(Scale / many), 1e-9);

        // a correlation of 1 - 2^-30, which leaves about 6 digits
        var r = 1 - Math.Pow(2, -30);
        var nearlySingular = Matrix<double>.From([[1, r], [r, 1]]);
        var y = Matrix<double>.From([[5, 5], [5, 5 + Math.Pow(2, -28)]]);
        Assert.Equal(13.7311913571701951, new InverseWishart(6, nearlySingular).LogDensity(y), 1e-5);
    }

    [Fact]
    public void LogDensity_OfThePosterior_IsPriorTimesLikelihoodDividedByTheEvidence()
    {
        Vector<double>[] points = [[1, 0, 2], [-3, 1, 1], [0.5, -4, 0]];
        var sum = new Matrix<double>(3, 3);
        foreach (var point in points) sum += point.OuterProduct(point);

        var prior = new InverseWishart(4, Scale);
        var posterior = new InverseWishart(4 + points.Length, Scale + sum);

        // the evidence is the probability of the points under the prior, so it is the same for every covariance
        double LogEvidence(Matrix<double> covariance)
        {
            var normal = new MultivariateNormal([0, 0, 0], covariance);

            return prior.LogDensity(covariance) + points.Sum(point => normal.LogDensity(point))
                - posterior.LogDensity(covariance);
        }

        var other = Matrix<double>.From([[1, 0.5, 0], [0.5, 2, 0], [0, 0, 3]]);
        Assert.Equal(LogEvidence(Scale), LogEvidence(other), 1e-12);
    }

    [Fact]
    public void Sample_WhenDrawnManyTimes_MatchesTheMeanAndTheWishart()
    {
        const int Count = 20_000;
        const double Degrees = 14.5;
        var inverse = new InverseWishart(Degrees, Scale);
        var random = new Random(1);

        var draws = Enumerable.Range(0, Count).Select(_ => inverse.Sample(random)).ToArray();

        var free = Degrees - 3;
        for (var i = 0; i < 3; i++)
        {
            for (var j = 0; j < 3; j++)
            {
                // the variance is from Press (1982), Applied Multivariate Analysis
                var (s, both) = (Scale[i, j], Scale[i, i] * Scale[j, j]);
                var variance = ((free + 1) * s * s + (free - 1) * both) / (free * (free - 1) * (free - 1) * (free - 3));
                AssertMean(s / (free - 1), draws.Average(draw => draw[i, j]), variance, Count);
            }
        }

        // x_{0,0} and 1 / (x^-1)_{2,2} use every entry. scale / x_{0,0} is a ChiSquared with 2 degrees of freedom fewer
        double[] first = [.. draws.Take(500).Select(x => Scale[0, 0] / x[0, 0])];
        var left = Cholesky<double>.Factorize(Scale).Inverse()[2, 2];
        double[] last = [.. draws.Take(500).Select(x => Cholesky<double>.Factorize(x).Inverse()[2, 2] / left)];
        AssertComesFrom(new ChiSquared(Degrees - 2), first);
        AssertComesFrom(new ChiSquared(Degrees), last);
    }

    [Fact]
    public void Sample_WhenTheScaleIsNearlySingular_KeepsTheCorrelation()
    {
        // a scale with a correlation of 1 - 1e-12. Going through its inverse would lose nearly all of the difference
        const double R = 1 - 1e-12;
        var inverse = new InverseWishart(1e6, Matrix<double>.From([[1, R], [R, 1]]));

        var draw = inverse.Sample(new Random(1));

        // the variance of the difference between the two values, compared with 2 - 2 * R
        var difference = draw[0, 0] + draw[1, 1] - 2 * draw[0, 1];
        Assert.InRange(difference / (draw[0, 0] * (2 - 2 * R)), 0.98, 1.02);
    }
}
