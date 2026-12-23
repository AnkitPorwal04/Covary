using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.GaussianProcesses.Tests;

/// <summary>Learns a temperature that depends on latitude and longitude from noisy thermometers.</summary>
public class TemperatureMapTests
{
    [Fact]
    public void Train_WhenGivenNoisyThermometers_RecoversTheMapAndKnowsItsOwnError()
    {
        const int Stations = 80;
        const int Places = 200;
        const double NoiseVariance = 0.09; // thermometers are typically wrong by 0.3 degrees

        var random = new Random(1);
        var noise = Normal.FromVariance(0, NoiseVariance);
        var x = RandomPlaces(Stations, random);
        double[] y = [.. Enumerable.Range(0, Stations).Select(i => Temperature(x.Row(i)) + noise.Sample(random))];

        // both length scales start at 5 degrees, so training has to find out that the inputs differ
        var kernel = new Rbf([5, 5], variance: 10);
        var start = new GaussianProcess(kernel, noiseVariance: 1, new ConstantMean(y.Average()));
        var result = new GaussianProcessTrainer(new Bfgs<double>(1e-4, 200)).Train(x, y, start);

        Assert.True(result.Converged);

        // the temperature changes more slowly with longitude than with latitude
        var trained = Assert.IsType<Rbf>(result.Model.Kernel);
        Assert.True(trained.LengthScales[1] > 1.5 * trained.LengthScales[0]);

        // a variance estimated from n observations has standard error root(2 / n) of itself, which is 16% here. Allow 4
        var tolerance = 4 * Math.Sqrt(2.0 / Stations) * NoiseVariance;
        Assert.Equal(NoiseVariance, result.Model.NoiseVariance, tolerance);

        var places = RandomPlaces(Places, random);
        var squaredError = 0.0;
        var expectedSquaredError = 0.0;
        for (var i = 0; i < Places; i++)
        {
            var prediction = result.Posterior.Predict(places.Row(i));
            var error = prediction.Mean - Temperature(places.Row(i));
            squaredError += error * error / Places;
            expectedSquaredError += prediction.Variance / Places;
        }

        // a single thermometer is typically wrong by 0.3, and the map should do better
        Assert.True(Math.Sqrt(squaredError) < 0.3);

        // the variance is the squared error the model expects. Nearby places are wrong together, so 200 places are
        // far fewer than 200 separate checks. Allow a factor of 3
        Assert.InRange(Math.Sqrt(squaredError / expectedSquaredError), 1.0 / 3, 3);
    }

    /// <summary>The true map in Celsius. Latitude changes it by up to 5 either way, and longitude by up to 2.</summary>
    private static double Temperature(ReadOnlySpan<double> place)
    {
        var (latitude, longitude) = (place[0], place[1]);

        return 12 + 5 * Math.Cos((latitude - 40) / 8) + 2 * Math.Sin(longitude / 15);
    }

    /// <summary>One place in each row: a latitude from 40 to 60, then a longitude from -10 to 30.</summary>
    private static Matrix<double> RandomPlaces(int count, Random random) =>
        Matrix<double>.Create(count, 2, (_, input) => input == 0
            ? 40 + 20 * random.NextDouble()
            : -10 + 40 * random.NextDouble());
}
