namespace Covary.GaussianProcesses;

/// <summary>The mean and variance of a function value, or of a new observation, at one point.</summary>
public readonly record struct Prediction(double Mean, double Variance)
{
    public double StandardDeviation => Math.Sqrt(Variance);
}
