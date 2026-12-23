using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;

namespace Covary.BayesianOptimization;

/// <summary>A Gaussian process trained on the tries so far. Every input runs from 0 to 1.</summary>
internal sealed class ScoreModel
{
    // where training starts, and what it falls back to when the tries say little
    // points half the box apart still tell something about each other, and noise is 10% of the spread of the scores
    private const double TypicalLengthScale = 0.5;
    private const double TypicalVariance = 1;
    private const double TypicalNoise = 0.01;

    private readonly Posterior _posterior;
    private readonly Scaling _scaling;

    private ScoreModel(Posterior posterior, Scaling scaling, bool isFlat)
    {
        _posterior = posterior;
        _scaling = scaling;
        IsFlat = isFlat;
    }

    /// <summary>Whether every score was equal, apart from rounding. The uncertainty then has no unit.</summary>
    public bool IsFlat { get; }

    public static ScoreModel Train(double[][] points, double[] scores)
    {
        // scaled scores have a mean of 0 and a variance of 1, which suits a zero mean and the settings above
        var scaling = Scaling.Fit(scores);
        var x = Matrix<double>.From(points);
        var y = scaling.Apply(scores);

        // equal scores do not show how the score varies. Training would call it flat and certain, and stop exploring
        // with a deviation of 1 they are at least 1 apart, unless Scaling saw only rounding and left them as they are
        var isFlat = y.Max() - y.Min() < 1;
        var posterior = isFlat
            ? StartingModel(x.Columns, TypicalLengthScale).Fit(x, y)
            : FitTrained(x, y);

        return new ScoreModel(posterior, scaling, isFlat);
    }

    /// <summary>The score at a point without noise, in the units of the scores.</summary>
    public Prediction Predict(ReadOnlySpan<double> point)
    {
        var scaled = _posterior.Predict(point);
        var deviation = _scaling.UndoSpread(scaled.StandardDeviation);

        return new Prediction(_scaling.Undo(scaled.Mean), deviation * deviation);
    }

    private static Posterior FitTrained(Matrix<double> x, double[] y)
    {
        // a short and a long length scale as well, since training can stop at a local maximum
        var typical = StartingModel(x.Columns, TypicalLengthScale);
        GaussianProcess[] starts =
        [
            StartingModel(x.Columns, TypicalLengthScale / 4),
            typical,
            StartingModel(x.Columns, TypicalLengthScale * 3)
        ];

        var optimizer = new SettingsPrior(new Bfgs<double>(tolerance: 1e-3, maxIterations: 100), typical.LogSettings);

        return new GaussianProcessTrainer(optimizer).Train(x, y, starts).Posterior;
    }

    // a length scale for each input, because the score may depend on one much more than on another
    private static GaussianProcess StartingModel(int inputs, double lengthScale)
    {
        double[] lengthScales = [.. Enumerable.Repeat(lengthScale, inputs)];

        return new GaussianProcess(new Rbf(lengthScales, TypicalVariance), TypicalNoise);
    }
}
