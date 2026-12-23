using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses.Tests;

/// <summary>
/// Whole models against numbers from outside Covary. They are from Python's mpmath with 50 digits, and scikit-learn
/// 1.9.0 gives the same.
/// </summary>
public class ReferenceValueTests
{
    private static readonly double[] X = [0, 0.4, 1.1, 3, 3.2];
    private static readonly double[] Y = [1, -2, 0.5, 4, 3];

    // the score uses the covariance of every pair, so it changes with any mistake in a kernel's formula
    public static TheoryData<Kernel, double> Scores => new()
    {
        { new Matern12(lengthScale: 1.5, variance: 2), -12.887693041132044 },
        { new Matern32(lengthScale: 1.5, variance: 2), -15.25739972476968 },
        { new Matern52(lengthScale: 1.5, variance: 2), -16.01252458174814 },
        { new RationalQuadratic(lengthScale: 1.5, alpha: 0.7, variance: 2), -16.95408342465743 },
        { new Periodic(lengthScale: 0.8, period: 2.7, variance: 2), -40.43780302625105 },
        { new Linear(slopeVariance: 0.7, interceptVariance: 2, center: 0), -17.976044465423461 }
    };

    [Theory]
    [MemberData(nameof(Scores))]
    public void LogMarginalLikelihood_ForEachKernel_AgreesWithReferenceValue(Kernel kernel, double expected)
    {
        var posterior = new GaussianProcess(kernel, noiseVariance: 0.3).Fit(X, Y);

        Assert.Equal(expected, posterior.LogMarginalLikelihood, 1e-11);
    }

    public static TheoryData<Kernel, double, double, double> TwoInputs => new()
    {
        { new Rbf([1.5, 4], 2), -13.415413985141798, 1.9984640610270736, 0.31398903352287015 },
        { new Matern12([1.5, 4], 2), -12.524563672856303, 1.5930501925885452, 1.1974427638896705 },
        { new Matern32([1.5, 4], 2), -12.813272787547234, 1.951652242941638, 0.70922145654978605 },
        { new Matern52([1.5, 4], 2), -13.013201650019259, 2.0241257403641383, 0.54544494625460926 },
        { new RationalQuadratic([1.5, 4], 0.7, 2), -14.201753536331772, 1.9619410907906222, 0.38128164640459924 }
    };

    // scikit-learn has no length scale for each input in its RationalQuadratic, so that one is from mpmath alone
    [Theory]
    [MemberData(nameof(TwoInputs))]
    public void Posterior_WithALengthScaleForEachInput_AgreesWithReferenceValues(
        Kernel kernel, double score, double mean, double variance)
    {
        var x = Matrix<double>.FromColumns(X, [1, -1, 0.3, 2, -0.5]);
        var posterior = new GaussianProcess(kernel, noiseVariance: 0.3).Fit(x, Y);
        var prediction = posterior.Predict([2, 0.5]);

        Assert.Equal(score, posterior.LogMarginalLikelihood, 1e-12);
        Assert.Equal(mean, prediction.Mean, 1e-13);
        Assert.Equal(variance, prediction.Variance, 1e-13);
    }

    [Fact]
    public void Posterior_WhenKernelsAreAddedAndMultiplied_AgreesWithReferenceValues()
    {
        // a wave that slowly changes its shape, with something rougher on top
        var kernel = new Rbf(4, 2) * new Periodic(1.1, 2.7, 1.5) + new Matern32(0.6, 0.5);

        var posterior = new GaussianProcess(kernel, noiseVariance: 0.3).Fit(X, Y);
        var prediction = posterior.Predict(2);

        Assert.Equal(-14.05367953492855, posterior.LogMarginalLikelihood, 1e-12);
        Assert.Equal(1.435187956791667, prediction.Mean, 1e-13);
        Assert.Equal(2.92222546251344, prediction.Variance, 1e-13);
        Assert.Equal(1.893888730382319, posterior.PredictJoint([2, 4.5]).Covariance[0, 1], 1e-13);
    }

    [Fact]
    public void Posterior_WhenACurveHasATrend_AgreesWithReferenceValuesFarFromTheObservations()
    {
        // the prior variance is 4 at x = 0, 6.8 at 2 and 1124 at 40, so nothing here may assume that it is the same
        var kernel = new Linear(slopeVariance: 0.7, interceptVariance: 2, center: 0)
            + new Rbf(lengthScale: 1.5, variance: 2);

        var posterior = new GaussianProcess(kernel, noiseVariance: 0.3).Fit(X, Y);
        var near = posterior.Predict(2);
        var far = posterior.Predict(40);

        Assert.Equal(-16.285263892079068, posterior.LogMarginalLikelihood, 1e-11);
        Assert.Equal(1.7639579662901014, near.Mean, 1e-12);
        Assert.Equal(0.30308206755899349, near.Variance, 1e-13);
        Assert.Equal(23.374128276678862, far.Mean, 1e-11);
        Assert.Equal(325.58893101541267, far.Variance, 1e-10);
        Assert.Equal(-1.4132659489665749, posterior.PredictJoint([2, 40]).Covariance[0, 1], 1e-11);
    }

    [Fact]
    public void Posterior_WhenNoiseIsTiny_KeepsItsDigits()
    {
        var posterior = new GaussianProcess(new Rbf(lengthScale: 1.5, variance: 2), noiseVariance: 1e-6).Fit(X, Y);

        // the noise is a two-millionth of the variance, which magnifies rounding and costs a few digits
        Assert.Equal(-373.1533136177166, posterior.LogMarginalLikelihood, 1e-9);
        Assert.Equal(6.717340732519947, posterior.Predict(2).Mean, 1e-11);
    }

    // training follows this gradient: how the score changes with the log of each setting, and of the noise last
    public static TheoryData<Kernel, double[]> Gradients => new()
    {
        { new Matern12(1.5, 2), [-1.789983206507905, 3.367366870316694, 1.281749156300389] },
        { new Matern32(1.5, 2), [-3.742221308281954, 3.004059428417996, 4.619908068486284] },
        { new Matern52(1.5, 2), [-3.513983092417769, 2.547154667590648, 5.970013165331189] },
        {
            new RationalQuadratic(1.5, alpha: 0.7, variance: 2),
            [-3.605734788821299, 0.2444776722028698, 2.82120934010669, 6.884891636556818]
        },
        {
            new Periodic(0.8, period: 2.7, variance: 2),
            [-0.1725754947687828, 42.32599980358676, -0.5101246140272144, 33.24809649723276]
        },
        {
            new Linear(0.7, interceptVariance: 2, center: 0),
            [0.5874488243308376, -0.3884550259303471, 10.37357290141407]
        },
        {
            new Rbf(4, 2) * new Periodic(1.1, 2.7, 1.5) + new Matern32(0.6, 0.5),
            [
                -3.543717210454347, 1.973027446128623, -0.6932839664050184, 17.87445557449195, 1.973027446128623,
                -0.4450386818202624, 1.804256320456875, 1.147743601311255
            ]
        }
    };

    // GPyTorch 1.15.2 finds the same, to 3e-13
    [Theory]
    [MemberData(nameof(Gradients))]
    public void Gradient_ForEachKernel_AgreesWithReferenceValues(Kernel kernel, double[] expected)
    {
        var model = new GaussianProcess(kernel, noiseVariance: 0.3);
        var objective = new NegativeLogMarginalLikelihood(model, Matrix<double>.FromColumns(X), Y);

        var gradient = -objective.Evaluate(model.LogSettings).Gradient;

        Assert.Equal(expected, gradient.ToArray(), (a, b) => Math.Abs(a - b) <= 1e-11);
    }

    public static TheoryData<Kernel, double, double[]> Trained => new()
    {
        { new Rbf(1, 1), -6.948419493201352, [1.496915471072, 0.678403561337, 0.0262819124466] },
        { new Matern32(1, 1), -8.355964698413174, [1.604011612489, 0.608614065228, 0.00802199155967] }
    };

    [Theory]
    [MemberData(nameof(Trained))]
    public void Train_WhenReadingsFollowASine_FindsTheHighestScore(Kernel kernel, double score, double[] settings)
    {
        // sin(x) with a little noise. The top was found with 50 digits, and GPyTorch 1.15.2 reaches it from the same
        // start, to about 1e-8
        double[] x = [0.3, 0.9, 1.4, 2.2, 3.1, 3.7, 4.6, 5.2, 6.3, 7, 8.1, 9.4];
        double[] y = [0.5, 0.53, 1.03, 0.75, 0, -0.55, -1.2, -0.91, -0.07, 0.99, 0.99, -0.01];
        var trainer = new GaussianProcessTrainer(new Bfgs<double>(tolerance: 1e-8, maxIterations: 100));

        var result = trainer.Train(x, y, new GaussianProcess(kernel, noiseVariance: 0.1));

        // Bfgs stops at a slope of 1e-8. The flattest way down from the top curves by 0.077, so a log setting can still
        // be 1e-8 / 0.077 = 1.3e-7 off. That lowers the score by less than 1e-14
        Assert.Equal(score, result.Posterior.LogMarginalLikelihood, 1e-11);
        var found = result.Model.LogSettings.ToArray().Select(Math.Exp).ToArray();
        Assert.Equal(settings, found, (a, b) => Math.Abs(a / b - 1) <= 1e-6);
    }
}
