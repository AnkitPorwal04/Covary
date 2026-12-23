using Covary.Numerics.Algebra;
using Covary.Numerics.Distributions;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Distributions;

/// <summary>
/// A distribution that is not in the library, written with its public members alone: one hill from Center - Width to
/// Center + Width, in the shape of 1 + cos(z). It has no formula for the quantile.
/// </summary>
internal sealed record RaisedCosine(double Center, double Width) : IContinuousDistribution
{
    // the variance for a width of 1
    private const double UnitVariance = 1 / 3.0 - 2 / (Math.PI * Math.PI);

    public double Mean => Center;
    public double Variance => Width * Width * UnitVariance;
    public double StandardDeviation => Math.Sqrt(Variance);

    /// <summary>Fits by the method of moments: the one with the mean and the variance of the values.</summary>
    public static RaisedCosine Fit(ReadOnlySpan<double> values) =>
        new(values.Mean(), values.PopulationStandardDeviation() / Math.Sqrt(UnitVariance));

    public double Density(double x) => Math.Exp(LogDensity(x));

    public double LogDensity(double x)
    {
        // (1 + cos(pi * z)) / (2 * width) with z = (x - center) / width, and 1 + cos(a) = 2 * cos(a / 2)^2
        var z = Math.Abs(x - Center) / Width;

        return z >= 1 ? double.NegativeInfinity : 2 * Math.Log(Math.Cos(Math.PI * z / 2)) - Math.Log(Width);
    }

    public double CumulativeProbability(double x) => ShareWithin((x - (Center - Width)) / Width);

    public double ProbabilityAbove(double x) => ShareWithin((Center + Width - x) / Width);

    public double Quantile(double probability)
    {
        if (!(probability is >= 0 and <= 1)) throw new ArgumentOutOfRangeException(nameof(probability));

        // the hill is symmetric, so measure from the closer end, where the digits are
        return probability <= 0.5
            ? Center - Width + Width * DistanceWith(probability)
            : Center + Width - Width * DistanceWith(1 - probability);
    }

    public double Sample(Random random) => Quantile(random.NextDouble());

    public double[] Sample(Random random, int count) =>
        [.. Enumerable.Range(0, count).Select(_ => Sample(random))];

    /// <summary>The probability up to a distance from an end, in widths.</summary>
    private static double ShareWithin(double distance)
    {
        if (distance <= 0) return 0;
        if (distance >= 2) return 1;

        // the area under the hill is (a - sin(a)) / (2 * pi). Close to the end the two almost cancel, so take the
        // series a^3 / 6 * (1 - a^2 / 20 * (1 - a^2 / 42 * (1 - ...)))
        var a = Math.PI * distance;
        var difference = a > 0.1
            ? a - Math.Sin(a)
            : a * a * a / 6 * (1 - a * a / 20 * (1 - a * a / 42 * (1 - a * a / 72)));

        return difference / (2 * Math.PI);
    }

    private static double DistanceWith(double share) => Root.Between(d => ShareWithin(d) - share, 0, 1);
}
