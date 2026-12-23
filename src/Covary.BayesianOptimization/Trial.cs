using Covary.Numerics.LinearAlgebra;

namespace Covary.BayesianOptimization;

/// <summary>An experiment that has been run: its inputs, and the score they gave.</summary>
public sealed record Trial(Vector<double> X, double Score);
