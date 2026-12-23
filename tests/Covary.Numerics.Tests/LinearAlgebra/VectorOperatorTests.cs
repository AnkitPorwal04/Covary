using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class VectorOperatorTests
{
    [Fact]
    public void Add_WhenLengthsMatch_ReturnsSumAndLeavesOperandsUnchanged()
    {
        var a = Vector<int>.From([1, -2]);
        var b = Vector<int>.From([3, 4]);

        var sum = a + b;

        Assert.Equal([4, 2], sum.AsSpan().ToArray());
        Assert.Equal([1, -2], a.AsSpan().ToArray());
        Assert.Equal([3, 4], b.AsSpan().ToArray());
    }

    [Fact]
    public void Subtract_WhenLengthsMatch_ReturnsDifference()
    {
        var a = Vector<int>.From([1, -2]);
        var b = Vector<int>.From([3, 4]);

        Assert.Equal([-2, -6], (a - b).AsSpan().ToArray());
    }

    [Fact]
    public void AddAndSubtract_WhenOneSideIsANumber_UseItForEveryEntry()
    {
        var v = Vector<int>.From([1, -2]);

        Assert.Equal([11, 8], (v + 10).ToArray());
        Assert.Equal([11, 8], (10 + v).ToArray());
        Assert.Equal([-9, -12], (v - 10).ToArray());
        Assert.Equal([9, 12], (10 - v).ToArray());
    }

    [Fact]
    public void Negate_WhenGivenMixedSigns_ReversesSigns()
    {
        var v = Vector<int>.From([2, 0, -3]);

        Assert.Equal([-2, 0, 3], (-v).AsSpan().ToArray());
    }

    [Fact]
    public void Negate_WhenGivenBytes_WrapsModulo256()
    {
        var v = Vector<byte>.From([0, 1, 128, 255]);

        Assert.Equal(new byte[] { 0, 255, 128, 1 }, (-v).AsSpan().ToArray());
    }

    [Fact]
    public void Multiply_WhenScalarIsOnEitherSide_ReturnsScaledVector()
    {
        var v = Vector<double>.From([3, -4]);

        Assert.Equal([1.5, -2], (v * 0.5).AsSpan().ToArray());
        Assert.Equal([1.5, -2], (0.5 * v).AsSpan().ToArray());
    }

    [Fact]
    public void Divide_WhenGivenScalar_DividesEachEntry()
    {
        var v = Vector<decimal>.From([1, -3]);

        Assert.Equal([0.5m, -1.5m], (v / 2m).AsSpan().ToArray());
    }

    [Fact]
    public void Add_WhenLengthsDiffer_ThrowsArgumentException()
    {
        var a = new Vector<int>(2);
        var b = new Vector<int>(3);

        var error = Assert.Throws<ArgumentException>(() => a + b);

        Assert.Equal("Vectors must be the same length, but have lengths 2 and 3", error.Message);
    }

    [Fact]
    public void Subtract_WhenLengthsDiffer_ThrowsArgumentException()
    {
        var a = new Vector<int>(2);
        var b = new Vector<int>(3);

        var error = Assert.Throws<ArgumentException>(() => a - b);

        Assert.Equal("Vectors must be the same length, but have lengths 2 and 3", error.Message);
    }
}
