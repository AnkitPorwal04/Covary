using System.Numerics;
using System.Numerics.Tensors;
using static Covary.Numerics.LinearAlgebra.NumberSize;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>How far rounding can move the answer to A * x = b.</summary>
internal static class Conditioning
{
    /// <summary>What Lu, BandedLu and SparseLu say if there is no single answer.</summary>
    public const string Singular =
        "Matrix is singular, to within rounding, so there is no solution or infinitely many. Look for a row that is " +
        "a combination of the others";

    /// <summary>What they say if <see cref="IsTooUncertain"/> is true for the answer.</summary>
    public const string TooUncertain =
        "Rounding can change this answer by a tenth or more. Look for a row that is almost a combination of the " +
        "others, or use double if this is float";

    /// <summary>
    /// True if an error can be a tenth of the answer or more, because then not even its first digit is certain.
    /// </summary>
    public static bool IsTooUncertain<T>(T error, T answer) where T : IFloatingPointIeee754<T> =>
        !(error <= answer / T.CreateChecked(10)); // true for NaN too

    /// <summary>
    /// Throws if a pivot of BandedLu or SparseLu is 0, to within rounding. Taken is the total size of what the steps
    /// before took from it, without the signs.
    /// </summary>
    public static void CheckPivot<T>(T pivot, T taken) where T : IFloatingPointIeee754<T>
    {
        // as in Lu, each step rounds by about epsilon * taken. Allow 10 times that for errors from earlier steps
        var error = T.CreateChecked(10) * Rounding.MachineEpsilon<T>() * taken;
        if (pivot == T.Zero || IsTooUncertain(error, T.Abs(pivot)))
            throw new CalculationException(Singular + ". If the rows only compare neighbours, fix one unknown");
    }

    /// <summary>
    /// Estimates the most that rounding can have moved an unknown, in an answer x of A * x = b. The two functions solve
    /// A * x = v and A^T * x = v for any v.
    /// </summary>
    public static double LargestError<T>(
        Matrix<T> a,
        Vector<T> x,
        Vector<T> b,
        Func<Vector<T>, Vector<T>> solve,
        Func<Vector<T>, Vector<T>> solveTransposed)
        where T : INumberBase<T>
    {
        // if x + error is the exact answer, then A * error = b - A * x, which is what x misses
        // rounding A and b hides up to epsilon of every term as well, so |A * error| is at most
        // d = |b - A * x| + epsilon * (|A| * |x| + |b|), and |error| is at most |A^-1| * d
        //
        // for x + y = 2 and x + 1.01y = 2.01, |A| * |x| + |b| is [4, 4.02], and A^-1 = [101, -100; -100, 100]
        // so x = 1 can be wrong by 101 * 4 + 100 * 4.02 = 806 epsilon, which is 3 of its 16 digits
        var epsilon = T.CreateChecked(Rounding.MachineEpsilonAsDouble<T>());
        var (absRow, absX) = (new T[x.Length], new T[x.Length]);
        Entries.Abs(x.AsSpan(), absX);
        var d = Vector<T>.Create(x.Length, i =>
        {
            Entries.Abs(a.Row(i), absRow);
            var size = TensorPrimitives.Dot<T>(absRow, absX) + T.Abs(b[i]);

            // storing a number loses at most half an epsilon, but one that was calculated has often lost more
            return T.Abs(b[i] - TensorPrimitives.Dot(a.Row(i), x.AsSpan())) + epsilon * size;
        });

        return LargestError(d, solve, solveTransposed);
    }

    /// <summary>Estimates the largest entry of |A^-1| * d, for a d with nothing below 0.</summary>
    public static double LargestError<T>(
        Vector<T> d, Func<Vector<T>, Vector<T>> solve, Func<Vector<T>, Vector<T>> solveTransposed)
        where T : INumberBase<T>
    {
        // with D = diag(d), its entries are the sums of magnitudes in the rows of A^-1 * D, or in the columns of its
        // transpose, D * A^-T
        return EstimateNorm<T>(
            d.Length, v => solveTransposed(v).PointwiseMultiply(d), v => solve(v.PointwiseMultiply(d)));
    }

    /// <summary>
    /// Solves A * x = b with one step of iterative refinement, for a sparse A and two functions that solve A * x = v
    /// and A^T * x = v for any v. It throws if rounding can change x by a tenth or more.
    /// </summary>
    public static Vector<T> SolveAndCheck<T>(
        SparseMatrix<T> a,
        Vector<T> b,
        Func<Vector<T>, Vector<T>> solve,
        Func<Vector<T>, Vector<T>> solveTransposed)
        where T : IFloatingPointIeee754<T>
    {
        // solve again for what the first answer misses, and add that
        var x = solve(b);
        x += solve(b - a * x);

        // d = |b - A * x| + epsilon * (|A| * |x| + |b|), as in LargestError
        var epsilon = Rounding.MachineEpsilon<T>();
        var missed = b - a * x;
        var d = Vector<T>.Create(x.Length, i => T.Abs(missed[i]) + epsilon * T.Abs(b[i]));
        foreach (var (row, column, value) in a.Entries) d[row] += epsilon * T.Abs(value * x[column]);

        var error = LargestError(d, solve, solveTransposed);
        if (IsTooUncertain(error, LargestMagnitude(x))) throw new CalculationException(TooUncertain);

        return x;
    }

    /// <summary>
    /// Estimates the 1-norm of a square matrix M, which is the largest sum of magnitudes in a column, from M * x and
    /// M^T * x alone. The estimate is never too large, apart from rounding, and usually more than half of it.
    /// </summary>
    public static double EstimateNorm<T>(
        int size, Func<Vector<T>, Vector<T>> multiply, Func<Vector<T>, Vector<T>> multiplyTransposed)
        where T : INumberBase<T>
    {
        // M * [1, 0, 0, ...] is the first column of M, so one product for each column would give every sum
        // Hager's method needs about 4 in all. If the magnitudes in x add up to 1, M * x is a weighted average of the
        // columns, up to their signs, so its sum is at most the largest. Climb from there to a single column
        //
        // start from an irregular x. With [1, 1, ...], two columns that almost cancel would look small
        var x = Vector<T>.Create(size, i => T.CreateChecked(Math.Sin(i + 1)));
        x /= TensorPrimitives.SumOfMagnitudes(x.AsSpan());
        var largest = 0.0;

        while (true)
        {
            var y = multiply(x);
            var sum = Magnitude(TensorPrimitives.SumOfMagnitudes(y.AsSpan()));
            if (!double.IsFinite(sum)) return double.PositiveInfinity;
            if (sum <= largest) return largest;
            largest = sum;

            // sum = signs . (M * x), so its gradient is M^T * signs. Move to the column where it rises fastest
            // a sign turns y into |y|, so it is 1 or -1, or |y| / y for a complex number
            var signs = Vector<T>.Create(size, i => y[i] == T.Zero ? T.One : T.Abs(y[i]) / y[i]);
            var gradient = multiplyTransposed(signs);
            var sizes = Vector<double>.Create(size, j => Magnitude(gradient[j]));
            var steepest = TensorPrimitives.IndexOfMax(sizes.AsSpan());
            x = Vector<T>.Create(size, j => j == steepest ? T.One : T.Zero);
        }
    }
}
