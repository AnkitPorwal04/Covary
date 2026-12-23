using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Optimization;

internal static class TestObjectives
{
    // the sum over pairs (x, y) of 100 * (y - x^2)^2 + (1 - x)^2, which is 0 where every number is 1
    public static Evaluation<double> Rosenbrock(Vector<double> point)
    {
        var value = 0.0;
        var gradient = new Vector<double>(point.Length);
        for (var i = 0; i < point.Length; i += 2)
        {
            var (x, y) = (point[i], point[i + 1]);
            var valley = y - x * x;

            value += 100 * valley * valley + (1 - x) * (1 - x);
            gradient[i] = -400 * x * valley - 2 * (1 - x);
            gradient[i + 1] = 200 * valley;
        }

        return new Evaluation<double>(value, gradient);
    }
}
