using Covary.Numerics.Distributions;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Numerics.Statistics;

/// <summary>
/// The studentized range: the largest minus the smallest of several values from one normal distribution, over an
/// independent estimate of its standard deviation. Every pair among them is at most this far apart.
/// </summary>
/// <param name="count">The number of values.</param>
internal sealed class StudentizedRange(int count)
{
    // the integrands are smooth bells, where evenly spaced points (the trapezium rule) converge faster than any power
    // of the step. This one leaves about 11 digits of a probability right for up to 100 values, and 7 for 1,000
    private const double Step = 0.125;

    // the probabilities of RangeAbove so far. They do not depend on q or on the degrees of freedom, so every pair of
    // groups can use them again
    private readonly Dictionary<double, double> _rangeAbove = [];

    /// <summary>The probability of more than q, if the estimate has these degrees of freedom.</summary>
    /// <exception cref="CalculationException">q or the degrees of freedom are NaN or infinite.</exception>
    public double ProbabilityAbove(double q, double degreesOfFreedom)
    {
        // q is a difference over its standard error, which rounds to 0 for values near 1e-162
        if (!double.IsFinite(q) || !double.IsFinite(degreesOfFreedom))
            throw new CalculationException(
                "The variance of the values is too small or too large for a double. Use another unit for them");

        if (q <= 0) return 1;

        // for an estimate s, and a true deviation of 1, the range has to be above w = q * s, so average that over s
        // x = v * s^2 is a ChiSquared with v degrees of freedom, and with u = log(w) the integrand is a bell:
        // integral of density(x) * x * P(range > exp(u)) * 2 du
        var v = degreesOfFreedom;

        // the bell gets narrower as v grows. Halving keeps the points of the larger step, so they can be used again
        var step = Step / 2;
        while (2 * step > Math.Sqrt(1 / v)) step /= 2;

        // a range is above w with a probability of about exp(-w^2 / 4), which moves the top from s = 1 to about here
        // start at a whole multiple of the step, so that every q uses the same points
        var logOfTop = Math.Log(q) - Math.Log(1 + q * q / (2 * v)) / 2;
        var top = step * Math.Round(logOfTop / step);

        // rounding can give 1.0000000000000002
        return Math.Min(1, 2 * step * (SumFrom(top, step) + SumFrom(top - step, -step)));

        double SumFrom(double start, double stride)
        {
            var sum = 0.0;
            for (var u = start; ; u += stride)
            {
                var s = Math.Exp(u) / q;
                var term = Math.Exp(GammaFunction.LogDensityTimesX(v / 2, v * s * s / 2)) * RangeAbove(u);
                if (term <= 1e-17 * sum) return sum;

                sum += term;
            }
        }
    }

    /// <summary>The q with this probability above it.</summary>
    /// <exception cref="CalculationException">The search does not converge.</exception>
    public double QuantileAbove(double probability, double degreesOfFreedom)
    {
        // the chance that any pair is too far apart is at most the sum over all n * (n - 1) / 2 pairs. So a StudentT
        // with the probability shared between them gives a q that is a little too large, and a good place to start
        var share = probability / (count * (count - 1.0));
        var logQ = Math.Log(-Math.Sqrt(2) * new StudentT(degreesOfFreedom).Quantile(share));
        var height = HeightAt(logQ);

        // the secant method: follow the line through the last two points to 0. In logs the curve is nearly straight,
        // so about 5 steps are enough, and it takes more only for a probability close to 1
        var step = -0.05;
        for (var i = 0; i < 100; i++)
        {
            if (Math.Abs(height) <= 1e-10) return Math.Exp(logQ);

            logQ += step;
            var next = HeightAt(logQ);
            step *= -next / (next - height);
            height = next;
        }

        throw new CalculationException($"Found no interval with a confidence of {1 - probability}");

        double HeightAt(double x) => Math.Log(ProbabilityAbove(Math.Exp(x), degreesOfFreedom) / probability);
    }

    /// <summary>The probability that the range of the standard normals is more than exp(logWidth).</summary>
    private double RangeAbove(double logWidth)
    {
        if (_rangeAbove.TryGetValue(logWidth, out var known)) return known;

        // any of the n values can be the largest, z, and the others are then below it: n * density(z) * below^(n - 1)
        // the range is at most w if they are also above z - w: n * density(z) * inside^(n - 1)
        // integrate the difference. As a^m - b^m = (a - b) * (a^(m-1) + a^(m-2) * b + ... + b^(m-1)), with a - b the
        // probability below z - w, nothing small is lost by subtracting
        var w = Math.Exp(logWidth);
        var sum = 0.0;
        for (var k = 0; k <= 18 / Step; k++)
        {
            var z = w / 2 - 9 + k * Step;
            var below = Normal.Standard.CumulativeProbability(z);
            var tooFar = Normal.Standard.CumulativeProbability(z - w);
            var inside = below - tooFar;

            var powers = 0.0;
            var power = 1.0;
            for (var i = 1; i < count; i++)
            {
                powers = powers * inside + power;
                power *= below;
            }

            sum += Normal.Standard.Density(z) * tooFar * powers;
        }

        return _rangeAbove[logWidth] = count * Step * sum;
    }
}
