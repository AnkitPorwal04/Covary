using System.Numerics;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>What the solvers share that take a function for A * x, and come closer to x in steps.</summary>
internal static class IterativeSolver
{
    /// <summary>Calls a function with a copy, because it may change the vector it is given.</summary>
    public static Vector<T> Apply<T>(Func<Vector<T>, Vector<T>> function, Vector<T> vector, string name)
        where T : INumberBase<T>
    {
        var result = function(vector[..]);
        if (result.Length != vector.Length)
            throw new ArgumentException($"Expected {vector.Length} values, but got {result.Length}", name);

        return result;
    }

    /// <summary>The solution x, with its residual worked out from x itself.</summary>
    public static LinearSolution<T> Finish<T>(
        Func<Vector<T>, Vector<T>> multiply, Vector<T> b, Vector<T> x, int iterations, T tolerance)
        where T : IFloatingPointIeee754<T>
    {
        // rounding makes the r of a solver drift away from b - A * x, so work that out once more
        var residual = (b - Apply(multiply, x, nameof(multiply))).Norm / b.Norm;

        return new LinearSolution<T>(x, residual, iterations, residual <= tolerance);
    }
}
