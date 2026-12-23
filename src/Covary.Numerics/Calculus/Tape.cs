using System.Buffers;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Calculus;

/// <summary>A value made during a calculation, which can pass its derivative back to what it was made from.</summary>
internal interface ITapeStep
{
    void PassBack();
}

/// <summary>The steps of one calculation, in the order they were made.</summary>
internal sealed class Tape
{
    private readonly List<ITapeStep> _steps = [];
    private readonly List<double[]> _copies = [];
    private readonly int _thread = Environment.CurrentManagedThreadId;
    private bool _isFinished;

    /// <summary>The tape of a step that is made from a and b. A constant has none.</summary>
    public static Tape? Shared(Tape? a, Tape? b)
    {
        if (a is not null && b is not null && a != b)
            throw new InvalidOperationException(
                "Variables of two calls of Gradient.ByReverseMode were used together. Use each one only inside the " +
                "function that it was given to");

        return a ?? b;
    }

    public void Add(ITapeStep step)
    {
        CheckUse();
        _steps.Add(step);
    }

    /// <summary>
    /// The entries of a matrix, row after row, which nobody changes until the tape is finished. The array can be longer
    /// than that.
    /// </summary>
    public double[] Copy(Matrix<double> matrix)
    {
        CheckUse();

        // borrowed, because a new array for each gradient takes longer than the product with the matrix
        var copy = ArrayPool<double>.Shared.Rent(matrix.Rows * matrix.Columns);
        _copies.Add(copy);
        for (var i = 0; i < matrix.Rows; i++) matrix.Row(i).CopyTo(copy.AsSpan(i * matrix.Columns));

        return copy;
    }

    /// <summary>
    /// Goes back from the last step to the first, so that each has its whole derivative before its turn.
    /// </summary>
    public void PassBack()
    {
        for (var i = _steps.Count - 1; i >= 0; i--)
        {
            _steps[i].PassBack();
            _steps.RemoveAt(i); // its turn is over, and a step can hold large matrices
        }
    }

    public void Finish()
    {
        _isFinished = true;
        foreach (var copy in _copies) ArrayPool<double>.Shared.Return(copy);

        // a variable that somebody keeps holds this tape, and would hold every step with it
        _copies.Clear();
        _steps.Clear();
    }

    private void CheckUse()
    {
        if (_isFinished)
            throw new InvalidOperationException(
                "This variable is from a call of Gradient.ByReverseMode that has ended. Use it only inside the " +
                "function that it was given to");
        if (Environment.CurrentManagedThreadId != _thread)
            throw new InvalidOperationException(
                "A variable of Gradient.ByReverseMode was used on another thread. Do the work of the function on one " +
                "thread, or run several calls side by side");
    }
}
