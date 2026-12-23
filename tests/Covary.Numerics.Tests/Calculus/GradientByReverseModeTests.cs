using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

namespace Covary.Numerics.Tests.Calculus;

public class GradientByReverseModeTests
{
    [Fact]
    public void ByReverseMode_WhenAnInputIsUsedTwice_MatchesHandWorking()
    {
        // f = x * y + sin(x) at (0, 3) is 0, and its derivatives are y + cos(x) = 4 and x = 0
        var (value, gradient) = Gradient.ByReverseMode(p => p[0] * p[1] + Variable.Sin(p[0]), [0, 3]);

        Assert.Equal(0, value);
        Assert.Equal([4, 0], gradient.ToArray());
    }

    [Fact]
    public void ByReverseMode_WhenTheFunctionIsTheAreaOfATriangle_MatchesHandWorking()
    {
        // Heron's formula. The derivative by the side a is a * (b^2 + c^2 - a^2) / (8 * area)
        // for sides of 3, 4 and 5 the area is 6, so it is 3 * 32 / 48, then 4 * 18 / 48, and 5 * 0 / 48
        static Variable Area(VariableVector sides)
        {
            var (a, b, c) = (sides[0], sides[1], sides[2]);
            var s = (a + b + c) / 2;
            return Variable.Sqrt(s * (s - a) * (s - b) * (s - c));
        }

        var (value, gradient) = Gradient.ByReverseMode(Area, [3, 4, 5]);

        Assert.Equal(6, value, 1e-14);
        Assert.Equal([2, 1.5, 0], gradient.ToArray().Select(x => Math.Round(x, 14)));
    }

    [Fact]
    public void ByReverseMode_WhenPupilsAreInSchools_MatchesTheGradientByHand()
    {
        // each school has a mean of its own, mean + spread * z, and those vary around one mean
        const int schools = 5, pupils = 40;
        var random = new Random(1);
        var scores = Vector<double>.Create(pupils, _ => 1 + 4 * random.NextDouble());
        int[] school = [.. Enumerable.Range(0, pupils).Select(i => i % schools)];

        Variable LogDensity(VariableVector p)
        {
            var (mean, logSpread, logNoise, z) = (p[0], p[1], p[2], p[3..]);
            var means = mean + Variable.Exp(logSpread) * z;
            var errors = (scores - means.At(school)) / Variable.Exp(logNoise);
            return -errors.Dot(errors) / 2 - pupils * logNoise - z.Dot(z) / 2;
        }

        Vector<double> point = [2.5, 0.3, -0.2, 0.1, -0.5, 1.2, 0, -1];
        var (spread, noise) = (Math.Exp(point[1]), Math.Exp(point[2]));
        double value = -pupils * point[2];
        Vector<double> expected = [0, 0, -pupils, 0, 0, 0, 0, 0];
        for (var i = 0; i < pupils; i++)
        {
            var z = point[3 + school[i]];
            var error = (scores[i] - point[0] - spread * z) / noise;
            value -= error * error / 2;
            expected[0] += error / noise;
            expected[1] += error / noise * spread * z;
            expected[2] += error * error;
            expected[3 + school[i]] += error / noise * spread;
        }

        for (var j = 3; j < point.Length; j++)
        {
            value -= point[j] * point[j] / 2;
            expected[j] -= point[j];
        }

        AssertClose(new Evaluation<double>(value, expected), Gradient.ByReverseMode(LogDensity, point), 1e-13);
    }

    [Fact]
    public void ByReverseMode_WhenALogisticRegressionIsLarge_MatchesTheGradientByHand()
    {
        const int rows = 1000, columns = 200;
        var random = new Random(1);
        var x = Matrix<double>.Create(rows, columns, (_, _) => random.NextDouble() - 0.5);
        var y = Vector<double>.Create(rows, _ => random.Next(2));
        var w = Vector<double>.Create(columns, _ => random.NextDouble() - 0.5);

        // the derivative of log(1 + e^z) is 1 / (1 + e^-z), so the gradient is x^T * (that - y)
        var scores = x * w;
        var value = scores.ToArray().Sum(z => Math.Log(1 + Math.Exp(z))) - scores.Dot(y);
        var gradient = x.Transpose() * Vector<double>.Create(rows, i => 1 / (1 + Math.Exp(-scores[i])) - y[i]);

        var result = Gradient.ByReverseMode(p =>
        {
            var z = x * p;
            return z.Map(s => Dual.Log(1 + Dual.Exp(s))).Sum() - z.Dot(y);
        }, w);

        AssertClose(new Evaluation<double>(value, gradient), result, 1e-12);
    }

    [Fact]
    public void ByReverseMode_WhenGivenToBfgs_FindsTheMinimumOfRosenbrock()
    {
        static Variable Rosenbrock(VariableVector p) =>
            100 * Variable.Pow(p[1] - p[0] * p[0], 2) + Variable.Pow(1 - p[0], 2);

        var result = new Bfgs<double>(1e-8, 100).Minimize(p => Gradient.ByReverseMode(Rosenbrock, p), [-1.2, 1]);

        Assert.Equal(1, result.Position[0], precision: 7);
        Assert.Equal(1, result.Position[1], precision: 7);
    }

    [Fact]
    public void ByReverseMode_RunsTheFunctionOnce()
    {
        var runs = 0;

        var (value, gradient) = Gradient.ByReverseMode(_ =>
        {
            runs++;
            return 7;
        }, new double[100]);

        Assert.Equal(1, runs);
        Assert.Equal(7, value);
        Assert.All(gradient.ToArray(), x => Assert.Equal(0, x)); // a constant does not change with any input
    }

    // ----- what a caller changes afterwards ------

    [Fact]
    public void ByReverseMode_WhenTheFunctionChangesWhatItUsed_StillGivesTheGradientAtTheTimeOfUse()
    {
        // [1, 2; 3, 4] * p, then its entry 1, times 5: that is 5 * (3 * x + 4 * y)
        var point = Vector<double>.From([1, 1]);
        var matrix = Matrix<double>.From([[1, 2], [3, 4]]);
        var weights = Vector<double>.From([5]);
        int[] positions = [1];

        var (value, gradient) = Gradient.ByReverseMode(p =>
        {
            var result = (matrix * p).At(positions).Dot(weights);
            (point[0], matrix[1, 0], weights[0], positions[0]) = (100, 100, 100, 0);
            return result;
        }, point);

        Assert.Equal(35, value);
        Assert.Equal([15, 20], gradient.ToArray());
    }

    [Fact]
    public void ByReverseMode_WhenOneMatrixIsRefilledForEachGroup_UsesEachFilling()
    {
        // 1 * x, then 2 * x and 3 * x, squared and added up: 14 * x^2 has the derivative 28 * x
        var group = new Matrix<double>(1, 1);

        var (value, gradient) = Gradient.ByReverseMode(p =>
        {
            Variable sum = 0;
            for (var i = 1; i <= 3; i++)
            {
                group[0, 0] = i;
                var y = group * p;
                sum += y.Dot(y);
            }

            return sum;
        }, [2]);

        Assert.Equal((56, 56), (value, gradient[0]));
    }

    // ----- wrong use ------

    [Fact]
    public void ByReverseMode_WhenAVariableIsFromAnEarlierCall_Throws()
    {
        Variable? kept = null;
        VariableVector? keptVector = null;
        Gradient.ByReverseMode(p =>
        {
            keptVector = p;
            return kept = p[0];
        }, [1]);

        Assert.Throws<InvalidOperationException>(() => Gradient.ByReverseMode(p => p[0] * kept!, [2]));
        Assert.Throws<InvalidOperationException>(() => Gradient.ByReverseMode(p => p.Dot(keptVector!), [2]));
        Assert.Throws<InvalidOperationException>(() => Gradient.ByReverseMode(_ => kept!, [2]));

        var error = Assert.Throws<InvalidOperationException>(() => kept! * 2);
        Assert.Contains("has ended", error.Message);
        Assert.Throws<InvalidOperationException>(() => new Matrix<double>(1, 1) * keptVector!);
    }

    [Fact]
    public void ByReverseMode_WhenAnInnerCallUsesAnOuterVariable_Throws()
    {
        // the inner result is a plain number, so the outer gradient would miss it
        Assert.Throws<InvalidOperationException>(
            () => Gradient.ByReverseMode(p => Gradient.ByReverseMode(q => q[0] * p[0], [2]).Value, [1]));
        Assert.Throws<InvalidOperationException>(
            () => Gradient.ByReverseMode(p => Gradient.ByReverseMode(_ => p[0] * 2, [2]).Value, [1]));
    }

    [Fact]
    public void ByReverseMode_WhenTheFunctionUsesAnotherThread_Throws()
    {
        var error = Assert.Throws<InvalidOperationException>(() => Gradient.ByReverseMode(p =>
        {
            Exception? thrown = null;
            var thread = new Thread(() => thrown = Record.Exception(() => p[0] * 2));
            thread.Start();
            thread.Join();
            throw thrown!;
        }, [1]));

        Assert.Contains("another thread", error.Message);
    }

    [Fact]
    public void ByReverseMode_WhenManyCallsRunSideBySide_KeepsThemApart()
    {
        // they share a matrix, and borrow the memory for its copies. 1 + 2 + ... + 100 is 5050
        var shared = Matrix<double>.Create(100, 1, (i, _) => i + 1);
        var gradients = new double[2000];

        Parallel.For(0, gradients.Length, i =>
            gradients[i] = Gradient.ByReverseMode(p => i * (shared * p).Sum(), [1]).Gradient[0]);

        Assert.All(gradients, (x, i) => Assert.Equal(5050.0 * i, x));
    }

    // ----- where there is no derivative ------

    [Fact]
    public void ByReverseMode_WhenAStepIsInfinitelySteep_IsNotFinite()
    {
        Assert.Equal(double.PositiveInfinity, Gradient.ByReverseMode(p => Variable.Sqrt(p[0]), [0]).Gradient[0]);

        // the true derivative is 0. For root(x) * root(x) it is 1, so 0 * infinity must not become a number
        Assert.Equal(double.NaN, Gradient.ByReverseMode(p => p[0] * Variable.Sqrt(p[0]), [0]).Gradient[0]);
        Assert.Equal(
            double.NaN,
            Gradient.ByReverseMode(p => Variable.Sqrt(p[0]) * Variable.Sqrt(p[0]), [0]).Gradient[0]);
    }

    [Fact]
    public void ByReverseMode_WhenASteepStepIsNotUsed_IgnoresIt()
    {
        var (_, gradient) = Gradient.ByReverseMode(p =>
        {
            var root = Variable.Sqrt(p[0]);
            return p[0] > 0 ? root : 3 * p[0];
        }, [0]);

        Assert.Equal(3, gradient[0]);
    }

    [Fact]
    public void ByReverseMode_WhenAnArgumentIsNotValid_Throws()
    {
        Assert.Throws<ArgumentNullException>("f", () => Gradient.ByReverseMode(null!, [1]));
        Assert.Throws<ArgumentException>("point", () => Gradient.ByReverseMode(p => p.Sum(), []));
    }

    private static void AssertClose(Evaluation<double> expected, Evaluation<double> actual, double tolerance)
    {
        Assert.Equal(expected.Value, actual.Value, tolerance * Math.Abs(expected.Value));
        Assert.InRange((expected.Gradient - actual.Gradient).Norm, 0, tolerance * expected.Gradient.Norm);
    }
}
