using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests;

public class CalculationExceptionTests
{
    [Fact]
    public void Calculation_WhenThereIsNoAnswer_CanBeCaughtAsAnArithmeticException()
    {
        // .NET's own DivideByZeroException is one too, so a single catch covers both
        var singular = Lu<double>.Factorize(Matrix<double>.From([[1, 2], [2, 4]]));

        Assert.ThrowsAny<ArithmeticException>(() => singular.Solve(Vector<double>.From([1, 2])));
    }
}
