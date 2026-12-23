using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.BayesianOptimization;

/// <summary>
/// Keeps training close to typical settings until there are enough tries to say otherwise. After four tries, the
/// likelihood alone can call every difference noise, or an input irrelevant, and then the search stops learning.
/// </summary>
internal sealed class SettingsPrior(IGradientOptimizer<double> optimizer, Vector<double> typical)
    : IGradientOptimizer<double>
{
    // log settings, so 1 means that a setting is usually within a factor of e = 2.7 of the typical one
    private const double Spread = 1;

    // experiments differ far more in noise: a simulation can have none, so allow a factor of e^3 = 20
    private const double NoiseSpread = 3;

    public OptimizationResult<double> Minimize(
        Func<Vector<double>, Evaluation<double>> objective,
        ReadOnlySpan<double> initial) =>
        optimizer.Minimize(logSettings => AddPrior(objective(logSettings), logSettings), initial);

    private Evaluation<double> AddPrior(Evaluation<double> likelihood, Vector<double> logSettings)
    {
        // Bayes: p(settings given scores) is p(scores given settings) * p(settings), times a constant
        // the objective is -log p(scores given settings), so add -log p(settings), and leave out constants
        // for a normal prior that is z^2 / 2 with derivative z / spread, where z = (setting - typical) / spread
        var value = likelihood.Value;
        var gradient = new double[logSettings.Length];

        for (var i = 0; i < gradient.Length; i++)
        {
            var spread = i == gradient.Length - 1 ? NoiseSpread : Spread; // the noise is always last
            var z = (logSettings[i] - typical[i]) / spread;

            value += z * z / 2;
            gradient[i] = z / spread;
        }

        return new Evaluation<double>(value, likelihood.Gradient + Vector<double>.From(gradient));
    }
}
