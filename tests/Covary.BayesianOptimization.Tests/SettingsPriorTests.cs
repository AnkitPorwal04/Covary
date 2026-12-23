using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.BayesianOptimization.Tests;

public class SettingsPriorTests
{
    [Theory]
    [InlineData(0, 2, 5)]
    [InlineData(1, 1, -4)]
    public void Minimize_WhenTheObjectiveIsALine_MovesEachSettingByItsSpreadSquared(
        double slope, double expectedSetting, double expectedNoise)
    {
        // slope * s + 1/2 * ((s - typical) / spread)^2 is lowest at s = typical - slope * spread^2
        // the spread is 1 for a setting and 3 for the noise, so they move from (2, 5) to (2 - 1, 5 - 9)
        // a slope of 0 is an objective that says nothing, and then the typical settings win
        var typical = Vector<double>.From([2, 5]);
        var prior = new SettingsPrior(new Bfgs<double>(1e-10, 100), typical);

        var result = prior.Minimize(
            s => new Evaluation<double>(slope * (s[0] + s[1]), Vector<double>.From([slope, slope])),
            initial: Vector<double>.From([0, 0]));

        Assert.Equal(expectedSetting, result.Position[0], precision: 8);
        Assert.Equal(expectedNoise, result.Position[1], precision: 8);
    }
}
