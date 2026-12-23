namespace Covary.Numerics.LinearAlgebra;

/// <summary>Where an iterative solver of A * x = b stopped.</summary>
/// <param name="X">The x that it reached. Check Converged before using it.</param>
/// <param name="RelativeResidual">
/// |b - A * x| / |b|, worked out from X itself. The relative error of X can be larger, by up to the condition number.
/// </param>
/// <param name="Iterations">The number of steps taken.</param>
/// <param name="Converged">True if RelativeResidual is at most the tolerance.</param>
public sealed record LinearSolution<T>(Vector<T> X, T RelativeResidual, int Iterations, bool Converged)
    where T : System.Numerics.IFloatingPointIeee754<T>;
