namespace Covary.Numerics.Statistics;

/// <summary>How the means of two groups differ, when every pair of several groups is compared.</summary>
/// <param name="First">The index of one group.</param>
/// <param name="Second">The index of the other, which is larger.</param>
/// <param name="Difference">The mean of the first minus the mean of the second.</param>
/// <param name="Interval">The interval for the difference. It is wider than for a single pair.</param>
/// <param name="PValue">
/// Adjusted for the number of groups: if all means are equal, the probability that any pair is at least this far apart,
/// in standard errors.
/// </param>
public readonly record struct GroupComparison(
    int First, int Second, double Difference, ConfidenceInterval Interval, double PValue);
