using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.ValueChecks;

namespace Covary.Numerics.Optimization;

internal static class ObjectiveEvaluation
{
    /// <summary>Where a search starts: a copy, so the result never shares the caller's list.</summary>
    public static Vector<T> StartAt<T>(ReadOnlySpan<T> initial) where T : System.Numerics.INumberBase<T>
    {
        CheckValues(initial, nameof(initial));

        return Vector<T>.From(initial);
    }

    /// <summary>How far to each side EstimateAt looks, for an input of a size near 1: 6e-6 for a double.</summary>
    private static T EstimateStep<T>() where T : System.Numerics.IFloatingPointIeee754<T>
    {
        // the slope of the line through two points close by. For a step h, rounding makes an error of about epsilon / h
        // in it, and the bend of the curve one of about h^2. They are equal at the cube root of epsilon
        // on a limit there is a point on one side only, and the error is about h
        return T.Cbrt(Rounding.MachineEpsilon<T>());
    }

    extension<T>(Func<Vector<T>, Evaluation<T>> objective) where T : System.Numerics.IFloatingPointIeee754<T>
    {
        /// <summary>The value and gradient at a position, or an error if the gradient has the wrong length.</summary>
        public Evaluation<T> EvaluateAt(Vector<T> position)
        {
            ArgumentNullException.ThrowIfNull(objective);

            // copy both ways, because the objective may change the vector it is given, or reuse the one it returns
            var evaluation = objective(position[..]);
            if (evaluation.Gradient.Length != position.Length)
                throw new ArgumentException(
                    $"The gradient has {evaluation.Gradient.Length} values, but the position has {position.Length}",
                    nameof(objective));

            return evaluation with { Gradient = evaluation.Gradient[..] };
        }
    }

    extension<T>(Func<Vector<T>, T> objective) where T : System.Numerics.IFloatingPointIeee754<T>
    {
        /// <summary>The value at a position, and an estimate of the gradient that stays within the limits.</summary>
        public Evaluation<T> EstimateAt(Vector<T> position, Limits<T> limits)
        {
            var step = EstimateStep<T>();

            var gradient = Vector<T>.Create(position.Length, i =>
            {
                var (below, above) = limits.Around(position, i, step);
                var width = above[i] - below[i];

                // an input with two equal limits cannot move
                return width == T.Zero ? T.Zero : (objective(above) - objective(below)) / width;
            });

            return new Evaluation<T>(objective(position[..]), gradient);
        }

        /// <summary>
        /// True if rounding could hide a slope above the tolerance from EstimateAt, because the objective rises so far
        /// over its step, to both sides of an input.
        /// </summary>
        public bool CanHideSlope(Vector<T> position, Limits<T> limits, T tolerance)
        {
            // x + y + 5 * (x - y)^2 falls without end where x = y. At -1e21 the step is 6e15, and the square rises by
            // 2e32 to both sides. That rounds to a multiple of 4e16, so the 1e16 from the slope of 1 is lost
            // a very steep objective with a tiny tolerance is refused too, even at its minimum, because the estimate
            // cannot tell the two apart
            var value = objective(position[..]);

            return Enumerable.Range(0, position.Length).Any(i =>
            {
                var (below, above) = limits.Around(position, i, EstimateStep<T>());
                var width = above[i] - below[i]; // before the objective, which may change them

                // the lower side: on a limit that is the position itself, where one side alone cannot hide a slope
                var rise = T.Min(objective(below), objective(above)) - value;

                return Rounding.MachineEpsilon<T>() * rise > tolerance * width;
            });
        }

        /// <summary>
        /// True if the objective is higher a longer step to each side of each input. A side that ends at a limit sooner
        /// does not count.
        /// </summary>
        public bool IsHigherAround(Vector<T> position, Limits<T> limits)
        {
            // the root of the step in EstimateAt, 0.0025 for a double. An estimate of 0 can be only rounding that hides
            // the slope, and that far away f has changed about 400 times as much. Downhill it is then lower or equal
            var step = T.Sqrt(EstimateStep<T>());
            var value = objective(position[..]);

            return Enumerable.Range(0, position.Length).All(i =>
            {
                var (below, above) = limits.Around(position, i, step);
                return IsHigherAt(below) && IsHigherAt(above);

                // !(a <= b) and not a > b, so that a side without a value does not count either
                bool IsHigherAt(Vector<T> side) => limits.IsOnLimit(side, i) || !(objective(side) <= value);
            });
        }
    }

    extension<T>(Evaluation<T> evaluation) where T : System.Numerics.IFloatingPointIeee754<T>
    {
        public bool IsFinite => T.IsFinite(evaluation.Value) && T.IsFinite(evaluation.Gradient.Norm);
    }
}
