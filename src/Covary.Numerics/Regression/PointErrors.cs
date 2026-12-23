using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Regression;

/// <summary>The standard error of each point, for a fit where some points count more than others.</summary>
internal static class PointErrors
{
    /// <summary>Errors for points that all count the same.</summary>
    public static double[] AllOne(int count) => Enumerable.Repeat(1.0, count).ToArray();

    /// <summary>Checks that every point has an error above 0. The names are those of the parameters.</summary>
    public static void CheckStandardErrors(ReadOnlySpan<double> standardErrors, ReadOnlySpan<double> y)
    {
        if (standardErrors.Length != y.Length)
            throw new ArgumentException(
                $"y has {y.Length} values, but standardErrors has {standardErrors.Length}. Give one for each point",
                nameof(standardErrors));

        for (var i = 0; i < standardErrors.Length; i++)
        {
            if (!double.IsFinite(standardErrors[i]) || standardErrors[i] <= 0)
                throw new ArgumentException(
                    $"standardErrors[{i}] is {standardErrors[i]}, but must be finite and above 0. If you do not know " +
                    "the errors, leave them all out, and every point counts the same", nameof(standardErrors));
        }
    }

    /// <summary>The mean of the values, where one with twice the error counts a quarter as much.</summary>
    public static double WeightedMean(Vector<double> values, Vector<double> errors)
    {
        var weights = Vector<double>.Create(errors.Length, i => 1 / (errors[i] * errors[i]));

        return values.PointwiseMultiply(weights).AsSpan().Mean() / weights.AsSpan().Mean();
    }

    /// <summary>The error of a new point like the others, which only exists if they all have the same.</summary>
    public static double OfNewPoint(Vector<double> errors)
    {
        foreach (var error in errors.AsSpan())
        {
            if (!Rounding.IsOnlyRounding(Math.Abs(error - errors[0]), errors[0]))
                throw new InvalidOperationException(
                    "The points have different standard errors, so that of a new point is not known. " +
                    "ConfidenceIntervalAt does not need it, and says where the true value is");
        }

        return errors[0];
    }
}
