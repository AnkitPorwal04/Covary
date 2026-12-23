using System.Numerics;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Statistics;

/// <summary>
/// The pairs of points (x, y) that are concordant, where the one with the larger x also has the larger y, and those
/// that are discordant, where it has the smaller y. Kendall's tau compares the two.
/// </summary>
internal sealed record ConcordantPairs(long Concordant, long Discordant, double Tau)
{
    public static ConcordantPairs Count<TX, TY>(ReadOnlySpan<TX> x, ReadOnlySpan<TY> y)
        where TX : INumber<TX> where TY : INumber<TY>
    {
        if (x.Length != y.Length)
            throw new ArgumentException($"x has {x.Length} values, but y has {y.Length}", nameof(y));
        if (x.Length < 2) throw new ArgumentException("At least two values are required", nameof(x));
        CheckFinite(x, nameof(x));
        CheckFinite(y, nameof(y));

        var pairs = x.Length * (x.Length - 1L) / 2;
        var untiedX = pairs - TiedPairs(x.ToArray());
        var untiedY = pairs - TiedPairs(y.ToArray());
        if (untiedX == 0) throw new CalculationException("x does not vary, so it has no correlation");
        if (untiedY == 0) throw new CalculationException("y does not vary, so it has no correlation");

        // comparing every pair takes n^2 / 2 steps. Knight (1966) sorts instead, in about n * log(n)
        // once the points are in order of x, a pair is discordant if the larger y comes first, which is an inversion
        // points with the same x are in order of y, so they give none
        var points = x.ToArray().Zip(y.ToArray()).ToArray();
        Array.Sort(points);
        var discordant = SortAndCountInversions([.. points.Select(point => point.Second)], new TY[x.Length]);

        // pairs that tie in both x and y were taken off twice, so add them back
        var untied = untiedX + untiedY - pairs + TiedPairs(points);
        var concordant = untied - discordant;

        // tau = (concordant - discordant) / pairs, but with ties that cannot reach 1
        // tau-b divides by root(untied_x * untied_y) in place of the pairs, and is 1 if x and y tie in the same places
        var tau = (concordant - discordant) / Math.Sqrt((double)untiedX * untiedY);

        return new ConcordantPairs(concordant, discordant, tau);
    }

    private static long TiedPairs<T>(IEnumerable<T> values) where T : notnull =>
        values.CountBy(value => value).Sum(ties => ties.Value * (ties.Value - 1L) / 2);

    /// <summary>Sorts the values, and counts the pairs that were in the wrong order.</summary>
    private static long SortAndCountInversions<T>(Span<T> values, Span<T> merged) where T : INumber<T>
    {
        if (values.Length < 2) return 0;

        // merge sort: sort each half, and then take the smaller of the first values left in them, again and again
        var left = values[..(values.Length / 2)];
        var right = values[left.Length..];
        var inversions = SortAndCountInversions(left, merged) + SortAndCountInversions(right, merged);

        var (i, j) = (0, 0);
        while (i < left.Length && j < right.Length)
        {
            if (left[i] <= right[j])
            {
                merged[i + j] = left[i++];
            }
            else
            {
                // this value of the right half came after all that is left of the left half, and is smaller
                inversions += left.Length - i;
                merged[i + j] = right[j++];
            }
        }

        // what is left of the right half is in its place already
        left[i..].CopyTo(values[(i + j)..]);
        merged[..(i + j)].CopyTo(values);

        return inversions;
    }
}
