using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The parts of a quasi-Newton method that do not depend on how it stores the curvature. Quasi-Newton means that the
/// curvature comes from successive gradients, and not from second derivatives.
/// </summary>
internal static class QuasiNewton
{
    /// <summary>
    /// Finds a length for the step: the whole of it, twice as far while the slope is still steep, or half as far until
    /// the objective decreases enough. Returns null if no length is good enough. A step beyond the limits is cut off
    /// there, for each input on its own.
    /// </summary>
    public static (Vector<T> Position, Evaluation<T> Evaluation)? Search<T>(
        Func<Vector<T>, Evaluation<T>> objective,
        Vector<T> position,
        Evaluation<T> current,
        Vector<T> direction,
        Limits<T> limits)
        where T : System.Numerics.IFloatingPointIeee754<T>
    {
        // a step must reach this fraction of the decrease that the slope promises. 1e-4 is the usual choice
        var sufficientDecrease = T.CreateChecked(1e-4);

        // the slope is still steep if more than this fraction of it is left at the end. 0.9 is the usual choice
        var stillSteep = T.CreateChecked(0.9);
        var two = T.CreateChecked(2);

        // slope = g . p, with the gradient g and the direction p = -H * g. It is negative while H is positive definite
        // rounding can spoil H, and then no length is worth trying
        var slope = current.Gradient.Dot(direction);
        // !(a < b) and not a >= b, so that NaN gives up too
        if (!(slope < T.Zero)) return null;

        // near the current position the objective is close to a quadratic, and the whole step reaches the minimum of
        // that, where the slope is 0. So try it first. If it is still steep there, the minimum is further on
        if (Try(T.One) is { } best)
        {
            var length = two;
            while (best.Evaluation.Gradient.Dot(direction) < stillSteep * slope
                   && Try(length) is { } further
                   && further.Evaluation.Value < best.Evaluation.Value)
            {
                best = further;
                length *= two;
            }

            return best;
        }

        // the objective is not like the quadratic that far away, so halve the step until it is
        // at a length of roundingError the quadratic was wrong by a factor of about 1e16 (for double), so give up
        var roundingError = Rounding.MachineEpsilon<T>();
        for (var length = T.One / two; length > roundingError; length /= two)
        {
            if (Try(length) is { } shorter) return shorter;
        }

        return null;

        // the end of a step of this length, or null if the objective has no value there or does not decrease enough
        (Vector<T> Position, Evaluation<T> Evaluation)? Try(T length)
        {
            var trialPosition = limits.Clamp(position + length * direction);

            // a straight line would change by g . s, for the step s that the limits leave. That is 0 if the step is too
            // small to move at all, and the limits can leave a step that goes uphill
            var straight = current.Gradient.Dot(trialPosition - position);
            if (!(straight < T.Zero)) return null;

            // a step that is too long can reach a covariance that is singular, or a value that is not finite
            if (EvaluateOrNull(objective, trialPosition) is not { IsFinite: true } trial) return null;

            // ask for a small fraction of what the straight line gives (the Armijo condition)
            // asking only for a lower value would allow endless tiny gains
            var highestAllowed = current.Value + sufficientDecrease * straight;

            // rounding can hide that decrease. Only the whole step may give an equal value: it can flatten the gradient
            var isLowEnough = trial.Value <= highestAllowed && (length == T.One || trial.Value < current.Value);
            return isLowEnough ? (trialPosition, trial) : null;
        }
    }

    /// <summary>The value and gradient at a position, or null if the objective has no answer there.</summary>
    private static Evaluation<T>? EvaluateOrNull<T>(Func<Vector<T>, Evaluation<T>> objective, Vector<T> position)
        where T : System.Numerics.IFloatingPointIeee754<T>
    {
        try
        {
            return objective.EvaluateAt(position);
        }
        catch (CalculationException)
        {
            return null;
        }
    }

    /// <summary>
    /// True if s . y is clearly above 0, for a step s and the change in gradient y that it caused. Then the slope along
    /// s went up, as it does around a minimum.
    /// </summary>
    public static bool ShowsCurvature<T>(Vector<T> s, Vector<T> y) where T : System.Numerics.IFloatingPointIeee754<T>
    {
        // the limit is above 0, because rounding leaves too few correct digits in a tiny s . y to divide by
        return s.Dot(y) > T.Sqrt(Rounding.MachineEpsilon<T>()) * s.Norm * y.Norm;
    }
}
