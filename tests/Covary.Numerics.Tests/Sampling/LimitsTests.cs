using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;

namespace Covary.Numerics.Tests.Sampling;

public class LimitsTests
{
    [Fact]
    public void EvaluateAt_ForEveryKindOfLimit_HasTheGradientOfItsValue()
    {
        // none, above 2, below 5, and from 2 to 5. A wrong gradient still gives the right draws, but far more slowly
        const double none = double.PositiveInfinity;
        var limits = Limits.Checked([3, 3, 3, 3], lower: [-none, 2, -none, 2], upper: [none, none, 5, 5]);
        static Evaluation<double> LogDensity(Vector<double> x) => new(-x.Dot(x) / 2, -x);

        Vector<double> y = [0.3, -0.4, 0.5, 0.6];
        var gradient = limits.EvaluateAt(LogDensity, y).Gradient;

        for (var i = 0; i < y.Length; i++)
        {
            const double distance = 1e-5;
            var (above, below) = (y[..], y[..]);
            above[i] += distance;
            below[i] -= distance;
            var change = limits.EvaluateAt(LogDensity, above).Value - limits.EvaluateAt(LogDensity, below).Value;

            Assert.Equal(change / (2 * distance), gradient[i], 1e-8);
        }
    }
}
