using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using Covary.Numerics.Statistics;
using BitOperations = System.Numerics.BitOperations;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Sampling;

/// <summary>
/// Whether chains have settled on one distribution, as far as one value of each draw shows it. The method is that of
/// Vehtari, Gelman, Simpson, Carpenter and Burkner (2021).
/// </summary>
/// <param name="RHat">Close to 1 once the chains agree. Above that, they differ from each other.</param>
/// <param name="EffectiveDraws">How many independent draws would tell as much.</param>
internal readonly record struct Convergence(double RHat, double EffectiveDraws)
{
    /// <param name="chains">The value in each draw, for each chain. All have the same length.</param>
    public static Convergence Of(double[][] chains)
    {
        double[] all = [.. chains.SelectMany(chain => chain)];
        if (!all.All(double.IsFinite)) return new Convergence(double.PositiveInfinity, 0);

        // chains with the same middle can still differ in how far they reach, so compare the distances from it too
        var median = all.Median();
        var values = Halves(NormalScores(chains));
        var distances = Halves(NormalScores([.. chains.Select(c => c.Select(x => Math.Abs(x - median)).ToArray())]));

        return new Convergence(
            Math.Max(RHatOf(values), RHatOf(distances)),
            Math.Min(EffectiveDrawsOf(values), EffectiveDrawsOf(distances)));
    }

    /// <summary>
    /// The effective draws for the mean of the values, which <see cref="Of"/> counts from ranks. A few huge values
    /// make a mean uncertain, and a rank hides how large they are.
    /// </summary>
    public static double EffectiveDrawsForMean(double[][] chains) => EffectiveDrawsOf(Halves(chains));

    /// <summary>The two halves of each chain. One that still drifts differs between them.</summary>
    private static double[][] Halves(double[][] chains)
    {
        var half = chains[0].Length / 2;
        return [.. chains.SelectMany(chain => new[] { chain[..half], chain[^half..] })];
    }

    /// <summary>
    /// Each value replaced by the one that a standard normal would have at its rank among all of them. So the check
    /// works for every distribution, also for one without a variance.
    /// </summary>
    private static double[][] NormalScores(double[][] chains)
    {
        double[] all = [.. chains.SelectMany(chain => chain)];
        var scores = SampleStatistics.Ranks<double>(all, nameof(chains));

        // rank r of n is at about r / n. These corrections of Blom keep the last one below 1
        // a chain that stays in its place repeats a value, so work it out only when it changes
        var (rank, score) = (double.NaN, double.NaN);
        for (var i = 0; i < scores.Length; i++)
        {
            if (scores[i] != rank)
                (rank, score) = (scores[i], Normal.Standard.Quantile((scores[i] - 0.375) / (scores.Length + 0.25)));
            scores[i] = score;
        }

        return [.. scores.Chunk(chains[0].Length)];
    }

    /// <summary>The variance within a chain, on average, and the variance of all chains together.</summary>
    private static (double Within, double Total) Variances(double[][] chains)
    {
        double n = chains[0].Length;
        var within = chains.Average(chain => chain.SampleVariance());
        var between = chains.Select(chain => chain.Mean()).ToArray().SampleVariance();

        return (within, (n - 1) / n * within + between);
    }

    /// <summary>The potential scale reduction factor of Gelman and Rubin.</summary>
    private static double RHatOf(double[][] chains)
    {
        // two chains that both vary by 1, around 0 and around 2: within is 1, the variance of 0 and 2 is 2, and the
        // total is 3. So together they are root(3) = 1.7 times as wide as one of them alone
        var (within, total) = Variances(chains);
        return total == 0 ? 1 : Math.Sqrt(total / within);
    }

    private static double EffectiveDrawsOf(double[][] chains)
    {
        // each draw resembles the ones before. If the correlation at lag k is r_k, then n draws tell as much about the
        // mean as n / (1 + 2 * sum_k(r_k)) independent ones
        // for r_k = 0.9^k the sum is 0.9 / 0.1 = 9, so 19 draws are worth one
        var (m, n) = (chains.Length, chains[0].Length);
        var (within, total) = Variances(chains);
        if (total == 0) return m * n; // every value is the same, so nothing is uncertain

        // r_k = 1 - (within - covariance_k) / total. Where chains sit in different places, total is above within, and
        // no lag brings the correlation down to 0. Then hardly any draw counts
        var covariances = Autocovariances(chains);
        double Correlation(int lag) => 1 - (within - covariances[lag]) / total;

        // far lags are only noise, and would add up. In pairs of r_{2k} + r_{2k + 1} the true sums are above 0 and only
        // fall, so stop at the first that is not above 0, and let none be above the one before (Geyer, 1992)
        double sum = 0, lowest = double.PositiveInfinity;
        for (var lag = 0; lag + 1 < n; lag += 2)
        {
            var pair = Correlation(lag) + Correlation(lag + 1);
            if (pair <= 0) break;

            lowest = Math.Min(lowest, pair);
            sum += lowest;
        }

        // the pairs begin with r_0 = 1, so 1 + 2 * sum_k(r_k) is 2 * sum - 1. Draws that jump back and forth can be
        // worth more than independent ones, but rarely by much, so limit that
        return m * n / Math.Max(2 * sum - 1, 1 / Math.Log10(m * n));
    }

    /// <summary>
    /// Entry k is sum_t(x_t * x_{t + k}) / (n - 1), for a chain x with a mean of 0. It is the average over the chains.
    /// </summary>
    private static double[] Autocovariances(double[][] chains)
    {
        // the Wiener-Khinchin theorem: the transform of the autocovariances is the squared size of the transform of x
        // the lags go round in a circle, so pad with zeros to twice the length to keep the end off the beginning
        // take two chains a and b as a + b * i. The real part of the result is then the sum for a plus that for b
        var n = chains[0].Length;
        var padded = (int)BitOperations.RoundUpToPowerOf2((uint)(2 * n));
        var power = new Vector<Complex>(padded);

        for (var c = 0; c < chains.Length; c += 2)
        {
            var (a, b) = (chains[c], chains[c + 1]);
            var (meanA, meanB) = (a.Mean(), b.Mean());
            var transform = FourierTransform.Forward(
                Vector<Complex>.Create(padded, t => t < n ? new Complex(a[t] - meanA, b[t] - meanB) : 0));

            for (var k = 0; k < padded; k++)
            {
                var (real, imaginary) = (transform[k].Real, transform[k].Imaginary);
                power[k] += real * real + imaginary * imaginary;
            }
        }

        var sums = FourierTransform.Inverse(power);
        return [.. Enumerable.Range(0, n).Select(k => sums[k].Real / (n - 1) / chains.Length)];
    }
}
