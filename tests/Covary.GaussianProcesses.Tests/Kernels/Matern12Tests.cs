using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class Matern12Tests : MaternTests
{
    protected override Kernel Create(double lengthScale, double variance) => new Matern12(lengthScale, variance);

    [Fact]
    public void Covariance_WhenDistanceDoubles_SquaresItsShareOfTheVariance()
    {
        var kernel = new Matern12(lengthScale: 2, variance: 3);

        // k = 3 * exp(-|x1 - x2| / 2), so a distance of 2 leaves 1 / e = 0.3679 of the variance, and 4 leaves 1 / e^2
        Assert.Equal(3 / Math.E, kernel.Covariance(5, 7), precision: 14);
        Assert.Equal(3 / (Math.E * Math.E), kernel.Covariance(5, 1), precision: 14);
    }

    [Fact]
    public void Gradient_WhenGivenWorkedExample_ReturnsExpectedGradient()
    {
        var gradient = new Matern12(lengthScale: 2, variance: 3).Gradient(1, 5);

        // the points are two length scales apart, so z = 2 and k = 3 / e^2
        Assert.Equal(2, gradient.Length);
        Assert.Equal(6 / (Math.E * Math.E), gradient[0], precision: 12); // log lengthScale: z * k
        Assert.Equal(3 / (Math.E * Math.E), gradient[1], precision: 12); // log variance: k
    }

    [Fact]
    public void Predict_WhenTheNearestObservationIsKnown_IgnoresTheOnesBehindIt()
    {
        // like a random walk: what happens after x = 1 depends on the value there, and not on how it got there
        // with one observation the mean is y * exp(-z), and here z = 0.5
        var model = new GaussianProcess(new Matern12(lengthScale: 1, variance: 2), noiseVariance: 0);

        var prediction = model.Fit([-1, 0, 1], [7, -4, 3]).Predict(1.5);

        Assert.Equal(3 * Math.Exp(-0.5), prediction.Mean, precision: 12);
        Assert.Equal(2 * (1 - Math.Exp(-1)), prediction.Variance, precision: 12);
    }
}
