using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Tests.LinearAlgebra;

namespace Covary.Numerics.Tests.Calculus;

public class JacobianTests
{
    [Fact]
    public void At_WhenFunctionHasTwoOutputs_MatchesHandWorking()
    {
        // x * y has the derivatives y = 4 and x = 3, and x + y has 1 and 1
        var jacobian = Jacobian.At(p => Vector<Dual>.From([p[0] * p[1], p[0] + p[1]]), Vector<double>.From([3, 4]));

        MatrixAssertions.AssertRows(jacobian, [4, 3], [1, 1]);
    }

    [Fact]
    public void At_WhenFunctionIsAMatrix_ReturnsTheMatrix()
    {
        // A * x changes by A * (a change in x), so its Jacobian is A at every point. This one has 2 inputs, 3 outputs
        var a = Matrix<Dual>.From([[1, 2], [3, 4], [5, 6]]);

        var jacobian = Jacobian.At(x => a * x, Vector<double>.From([7, 8]));

        MatrixAssertions.AssertRows(jacobian, [1, 2], [3, 4], [5, 6]);
    }

    [Fact]
    public void At_ForSphericalCoordinates_HasTheKnownDeterminant()
    {
        // the volume element in spherical coordinates is r^2 * sin(theta) dr dtheta dphi
        static Vector<Dual> ToCartesian(Vector<Dual> p) => Vector<Dual>.From([
            p[0] * Dual.Sin(p[1]) * Dual.Cos(p[2]),
            p[0] * Dual.Sin(p[1]) * Dual.Sin(p[2]),
            p[0] * Dual.Cos(p[1])]);

        var random = new Random(1);
        for (var i = 0; i < 100; i++)
        {
            var (r, theta, phi) = (5 * random.NextDouble(), 3 * random.NextDouble(), 6 * random.NextDouble());

            var jacobian = Jacobian.At(ToCartesian, Vector<double>.From([r, theta, phi]));

            Assert.Equal(r * r * Math.Sin(theta), Lu<double>.Factorize(jacobian).Determinant, 1e-13);
        }
    }

    [Fact]
    public void At_WhenFunctionReusesItsVectors_IsNotAffected()
    {
        var outputs = new Vector<Dual>(2);

        var jacobian = Jacobian.At(p =>
        {
            outputs[0] = p[0] * p[1];
            outputs[1] = p[0] + p[1];
            p[0] = 0;
            return outputs;
        }, Vector<double>.From([3, 4]));

        MatrixAssertions.AssertRows(jacobian, [4, 3], [1, 1]);
    }

    [Theory]
    [InlineData(1, 2)]
    [InlineData(2, 1)]
    public void At_WhenTheNumberOfOutputsChanges_ThrowsArgumentException(int first, int second)
    {
        var runs = 0;
        var error = Assert.Throws<ArgumentException>(
            "f", () => Jacobian.At(_ => new Vector<Dual>(runs++ == 0 ? first : second), new Vector<double>(2)));

        Assert.Contains($"f returned {second} values for input 1, but {first} for input 0", error.Message);
    }

    [Fact]
    public void At_WhenThePointHasNoFiniteValues_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>("point", () => Jacobian.At(p => p, new Vector<double>(0)));
        Assert.Throws<ArgumentException>("point", () => Jacobian.At(p => p, Vector<double>.From([1, double.NaN])));
    }

    [Fact]
    public void At_WhenFunctionIsNull_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>("f", () => Jacobian.At(null!, new Vector<double>(1)));
    }
}
