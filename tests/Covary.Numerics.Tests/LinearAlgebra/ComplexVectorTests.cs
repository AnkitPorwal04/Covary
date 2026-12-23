using Covary.Numerics.LinearAlgebra;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class ComplexVectorTests
{
    [Fact]
    public void Dot_WhenGivenOneAndI_ReturnsZero()
    {
        var v = Vector<Complex>.From([1, Complex.ImaginaryOne]);

        Assert.Equal(Complex.Zero, v.Dot(v));
    }

    [Fact]
    public void InnerProduct_WhenGivenComplexValues_ConjugatesFirstVector()
    {
        var a = Vector<Complex>.From([new Complex(1, 2), 3]);
        var b = Vector<Complex>.From([2, Complex.ImaginaryOne]);

        Assert.Equal(new Complex(2, -1), a.InnerProduct(b));
        Assert.Equal(new Complex(2, 1), b.InnerProduct(a));
    }

    [Fact]
    public void SquaredNorm_WhenGivenOneAndI_ReturnsTwo()
    {
        var v = Vector<Complex>.From([1, Complex.ImaginaryOne]);

        Assert.Equal(2, v.SquaredNorm);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e200)] // the squares are infinite in a double
    public void Norm_WhenGivenComplexValues_ReturnsRealLength(double unit)
    {
        var v = Vector<Complex>.From([new Complex(1, 2) * unit, new Complex(-2, 4) * unit]);

        Assert.Equal(5, v.Norm / unit, precision: 12);
    }

    [Fact]
    public void InnerProduct_WhenLengthsDiffer_ThrowsArgumentException()
    {
        var a = new Vector<Complex>(2);
        var b = new Vector<Complex>(3);

        Assert.Throws<ArgumentException>(() => a.InnerProduct(b));
    }
}
