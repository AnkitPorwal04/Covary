using Covary.Numerics.Optimization;
using static Covary.Numerics.SpecialFunctions.SmallArguments;

namespace Covary.Numerics.Distributions;

/// <summary>
/// The shape of a tail. Bend turns a Gumbel into any <see cref="GeneralizedExtremeValue"/>, and an exponential into any
/// <see cref="GeneralizedPareto"/>: a shape above 0 stretches large values, and one below 0 gives them a limit.
/// </summary>
internal static class TailShape
{
    // below this, exp(u) - 1 and log(1 + u) are u, to the last digit
    private const double NoBend = 1e-16;

    // where the search for a shape gives up. From a shape of 1 on there is not even a mean
    private const double LargestShape = 10;

    /// <summary>
    /// (exp(shape * y) - 1) / shape, which tends to y as the shape goes to 0. A y of 2 becomes 3.4 for a shape of 0.5,
    /// and 1.3 for -0.5, where nothing gets above 2.
    /// </summary>
    public static double Bend(double y, double shape) =>
        shape == 0 || Math.Abs(shape * y) < NoBend ? y : ExpMinusOne(shape * y) / shape;

    /// <summary>
    /// The y with Bend(y) = z, which is log(1 + shape * z) / shape. Beyond the limit of Bend, at z = -1 / shape, it is
    /// infinite.
    /// </summary>
    public static double Straighten(double z, double shape) =>
        shape == 0 || Math.Abs(shape * z) < NoBend ? z : LogOnePlus(Math.Max(-1, shape * z)) / shape;

    /// <summary>
    /// Fits a shape to values from 0 to 1. fitWith straightens them with a given shape, fits a distribution without a
    /// shape to what comes out, and bends that back.
    /// </summary>
    public static T MostLikely<T>(double[] values, Func<double, T> fitWith, Func<T, double> shapeOf)
        where T : IContinuousDistribution
    {
        // the largest value is 1, so 1 + shape * 1 has to stay above 0. Its log can be any number, and is 0 for no bend
        T FitAt(double log) => fitWith(ExpMinusOne(log));
        double LogLikelihood(T fit) => values.Sum(fit.LogDensity);

        // from there, walk uphill to the first top
        const double Step = 0.5;
        var top = 0.0;
        var height = LogLikelihood(FitAt(top));
        var step = LogLikelihood(FitAt(Step)) > height ? Step : -Step;
        for (var next = FitAt(step); LogLikelihood(next) > height; next = FitAt(top + step))
        {
            CheckShape(next);
            top += step;
            height = LogLikelihood(next);
        }

        var best = FitAt(Minimum.Between(log => -LogLikelihood(FitAt(log)), top - Step, top + Step).Position);
        CheckShape(best);
        return best;

        // for a shape below -1, the density is infinite at the upper end, so the closer that end comes to the largest
        // value, the more likely the values are, without a top. The same can happen at a lower end, for a large shape
        void CheckShape(T fit)
        {
            if (shapeOf(fit) is not (> -1 and < LargestShape))
                throw new CalculationException(
                    "values have no most likely shape, which is common with fewer than about 30 values. Pass more, " +
                    "or leave the shape out: FitGumbel for the highest of many, or Exponential.Fit for how far " +
                    "values are above a threshold");
        }
    }
}
