using System.Globalization;
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.LinearAlgebra;

public class VectorTests
{
    [Fact]
    public void Create_WhenGivenAnEntryFunction_ReturnsFilledVector()
    {
        var v = Vector<double>.Create(3, i => 2 * i + 1);

        Assert.Equal(3, v.Length);
        Assert.Equal([1, 3, 5], v.AsSpan().ToArray());
    }

    [Fact]
    public void Brackets_WhenAVectorIsExpected_MakeOne()
    {
        Vector<double> v = [0, 10];
        Vector<double> longer = [.. v, 3];
        Vector<double> empty = [];
        Vector<Complex> complex = [1, Complex.ImaginaryOne];

        Assert.Equal([0, 10], v.ToArray());
        Assert.Equal([0, 10, 3], longer.ToArray());
        Assert.Equal(0, empty.Length);
        Assert.Equal([1, Complex.ImaginaryOne], complex.ToArray());
        Assert.Equal([1, 12], (v + [1, 2]).ToArray());
    }

    [Fact]
    public void Brackets_WhenTheSourceChanges_KeepTheirOwnValues()
    {
        double[] array = [1, 2];
        var source = Vector<double>.From([3, 4]);
        Vector<double> v = [.. array, .. source];

        array[0] = 10;
        source[0] = 30;

        Assert.Equal([1, 2, 3, 4], v.ToArray());
    }

    [Fact]
    public void ToArray_WhenTheArrayChanges_LeavesTheVectorAsItWas()
    {
        Vector<double> v = [1, 2];

        v.ToArray()[0] = 10;

        Assert.Equal(1, v[0]);
    }

    [Fact]
    public void Conversion_WhenAListIsExpected_GivesTheValues()
    {
        ReadOnlySpan<double> list = Vector<double>.From([1, 2, 3]);

        Assert.Equal([1, 2, 3], list.ToArray());
        Assert.Throws<ArgumentNullException>("vector", () =>
        {
            ReadOnlySpan<double> none = (Vector<double>)null!;
        });
    }

    [Fact]
    public void Foreach_WhenGivenAVector_VisitsEachValueInOrder()
    {
        var visited = new List<double>();
        foreach (var value in Vector<double>.From([3, 1, 2]))
        {
            visited.Add(value);
        }

        Assert.Equal([3, 1, 2], visited);
    }

    [Fact]
    public void From_WhenInputArrayChanges_ReturnsOriginalValues()
    {
        double[] values = [1, 2, 3];
        var v = Vector<double>.From(values);

        values[1] = 10;

        Assert.Equal([1, 2, 3], v.AsSpan().ToArray());
    }

    [Fact]
    public void AsSpan_WhenVectorChanges_ReflectsNewValues()
    {
        var v = new Vector<double>(3);
        var values = v.AsSpan();

        v[1] = 4;

        Assert.Equal([0, 4, 0], values.ToArray());
    }

    [Fact]
    public void AsWritableSpan_WhenSpanChanges_ChangesVector()
    {
        var v = Vector<double>.From([1, 2, 3]);

        v.AsWritableSpan()[1] = 4;

        Assert.Equal([1, 4, 3], v.AsSpan().ToArray());
    }

    [Fact]
    public void Concat_WhenLengthsDiffer_PreservesOrderAndCopiesBothVectors()
    {
        var a = Vector<int>.From([1, 2]);
        var b = Vector<int>.From([3, 4, 5]);

        var result = Vector<int>.Concat(a, b);
        a[0] = 10;
        b[0] = 20;

        Assert.Equal([1, 2, 3, 4, 5], result.AsSpan().ToArray());
    }

    [Fact]
    public void Concat_WhenOneVectorIsEmpty_ReturnsCopyOfOtherVector()
    {
        var empty = new Vector<double>(0);
        var v = Vector<double>.From([1, 2]);

        var left = Vector<double>.Concat(empty, v);
        var right = Vector<double>.Concat(v, empty);
        v[0] = 10;

        Assert.Equal([1, 2], left.AsSpan().ToArray());
        Assert.Equal([1, 2], right.AsSpan().ToArray());
    }

    [Fact]
    public void Concat_WhenBothVectorsAreEmpty_ReturnsEmptyVector()
    {
        var result = Vector<int>.Concat(new Vector<int>(0), new Vector<int>(0));

        Assert.Equal(0, result.Length);
    }

    [Fact]
    public void Concat_WhenSplitAtAnyIndex_ReconstructsOriginalVector()
    {
        var v = Vector<double>.From([1, 2, 3, 4]);

        for (var i = 0; i <= v.Length; i++)
        {
            var result = Vector<double>.Concat(v[..i], v[i..]);

            Assert.Equal(v.AsSpan().ToArray(), result.AsSpan().ToArray());
        }
    }

    [Fact]
    public void Slice_WhenGivenStartAndEnd_ExcludesEnd()
    {
        var v = Vector<int>.From([1, 2, 3, 4, 5]);

        Assert.Equal([2, 3, 4], v[1..4].AsSpan().ToArray());
    }

    [Fact]
    public void Slice_WhenCountingFromEnd_ReturnsExpectedValues()
    {
        var v = Vector<int>.From([1, 2, 3, 4, 5]);

        Assert.Equal([4, 5], v[^2..].AsSpan().ToArray());
        Assert.Equal([1, 2, 3, 4], v[..^1].AsSpan().ToArray());
        Assert.Equal([2, 3, 4], v[1..^1].AsSpan().ToArray());
    }

    [Fact]
    public void Slice_WhenGivenFullRange_ReturnsIndependentCopy()
    {
        var v = Vector<int>.From([1, 2, 3]);

        var copy = v[..];
        copy[0] = 10;
        v[1] = 20;

        Assert.Equal([1, 20, 3], v.AsSpan().ToArray());
        Assert.Equal([10, 2, 3], copy.AsSpan().ToArray());
    }

    [Fact]
    public void Slice_WhenRangeIsEmpty_ReturnsEmptyVector()
    {
        var v = Vector<int>.From([1, 2, 3]);

        Assert.Equal(0, v[1..1].Length);
        Assert.Equal(0, new Vector<int>(0)[..].Length);
    }

    [Fact]
    public void Dot_WhenGivenWorkedExample_ReturnsExpectedValue()
    {
        var a = Vector<double>.From([1, -2, 3]);
        var b = Vector<double>.From([4, 5, 0.5]);

        Assert.Equal(-4.5, a.Dot(b));
        Assert.Equal(-4.5, b.Dot(a));
    }

    [Fact]
    public void Dot_WhenGivenBytes_ReturnsExpectedValue()
    {
        var a = Vector<byte>.From([2, 3]);
        var b = Vector<byte>.From([5, 7]);

        Assert.Equal((byte)31, a.Dot(b));
    }

    [Fact]
    public void Dot_WhenThereAreAMillionFloats_KeepsTheirDigits()
    {
        // a float of 0.1 is 13421773 / 2^27, and a double holds a million of those exactly
        // added one after another they come to 100,958, and in 4 to 64 sums side by side they are still 15 to 240 out
        const int Count = 1_000_000;
        var tenths = Vector<float>.Create(Count, _ => 0.1f);
        var ones = Vector<float>.Create(Count, _ => 1);
        var expected = Count * (double)0.1f;

        Assert.Equal(expected, tenths.Dot(ones), tolerance: 1);
        Assert.Equal(expected, (Matrix<float>.Create(1, Count, (_, _) => 0.1f) * ones)[0], tolerance: 1);
    }

    [Fact]
    public void PointwiseMultiply_WhenLengthsMatch_MultipliesMatchingEntries()
    {
        var a = Vector<double>.From([1, -2, 3]);
        var b = Vector<double>.From([4, 5, 0.5]);

        Assert.Equal([4, -10, 1.5], a.PointwiseMultiply(b).AsSpan().ToArray());
    }

    [Fact]
    public void OuterProduct_WhenLengthsDiffer_ReturnsEveryPairOfProducts()
    {
        var a = Vector<int>.From([1, -2]);
        var b = Vector<int>.From([3, 4, 5]);

        AssertRows(a.OuterProduct(b), [3, 4, 5], [-6, -8, -10]);
    }

    [Theory]
    [InlineData(0, 3)]
    [InlineData(2, 0)]
    [InlineData(0, 0)]
    public void OuterProduct_WhenEitherVectorIsEmpty_PreservesBothLengths(int rows, int columns)
    {
        var a = new Vector<double>(rows);
        var b = new Vector<double>(columns);

        var product = a.OuterProduct(b);

        Assert.Equal(rows, product.Rows);
        Assert.Equal(columns, product.Columns);
    }

    [Fact]
    public void OuterProduct_WhenValuesAreComplex_DoesNotConjugate()
    {
        var i = System.Numerics.Complex.ImaginaryOne;
        var v = Vector<System.Numerics.Complex>.From([i]);

        Assert.Equal(i * i, v.OuterProduct(v)[0, 0]);
    }

    [Fact]
    public void SquaredNorm_WhenGivenWorkedExample_ReturnsSumOfSquares()
    {
        var v = Vector<double>.From([-2, 1, 3]);

        Assert.Equal(14, v.SquaredNorm);
    }

    [Fact]
    public void Norm_WhenGivenWorkedExample_ReturnsLength()
    {
        var v = Vector<double>.From([-3, 4]);

        Assert.Equal(5, v.Norm);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void Norm_WhenVectorIsZero_ReturnsZero(int length)
    {
        var v = new Vector<double>(length);

        Assert.Equal(0, v.Norm);
    }

    [Theory]
    [InlineData(1e-200)] // the squares are 0 in a double
    [InlineData(1e-160)] // here so small that they lose digits
    [InlineData(1e200)] // and here infinite
    public void Norm_WhenSquaresDoNotFit_ReturnsLength(double unit)
    {
        var v = Vector<double>.From([3 * unit, 4 * unit]);

        Assert.Equal(5, v.Norm / unit, precision: 14);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void Norm_WhenAValueIsNotFinite_IsNotFinite(double value)
    {
        Assert.False(double.IsFinite(Vector<double>.From([1, value]).Norm));
    }

    [Fact]
    public void Norm_WhenGivenSinglePrecisionValues_ReturnsLength()
    {
        var v = Vector<float>.From([3, -4]);

        Assert.Equal(5f, v.Norm);
    }

    [Fact]
    public void Norm_WhenManyLargeFloatsAreAdded_LosesNoDigits()
    {
        // the squares are 1e40, too large for a float. One by one, a million terms would round the later ones away
        var norm = Vector<float>.Create(1_000_000, _ => 1e20f).Norm;

        Assert.Equal(1000, norm / 1e20f, 1e-3f);
    }

    [Fact]
    public void Slice_WhenRangeIsInvalid_ThrowsArgumentOutOfRangeException()
    {
        var v = Vector<int>.From([1, 2, 3]);

        Assert.Throws<ArgumentOutOfRangeException>(() => v[2..1]);
        Assert.Throws<ArgumentOutOfRangeException>(() => v[..4]);
        Assert.Throws<ArgumentOutOfRangeException>(() => v[^4..]);
    }

    [Fact]
    public void Dot_WhenLengthsDiffer_ThrowsArgumentException()
    {
        var a = new Vector<double>(2);
        var b = new Vector<double>(3);

        var error = Assert.Throws<ArgumentException>(() => a.Dot(b));

        Assert.Equal("Vectors must be the same length, but have lengths 2 and 3", error.Message);
    }

    [Fact]
    public void PointwiseMultiply_WhenLengthsDiffer_ThrowsArgumentException()
    {
        var a = new Vector<double>(2);
        var b = new Vector<double>(3);

        var error = Assert.Throws<ArgumentException>(() => a.PointwiseMultiply(b));

        Assert.Equal("Vectors must be the same length, but have lengths 2 and 3", error.Message);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(-1)]
    public void Indexer_WhenIndexIsOutside_NamesItAndTheLength(int index)
    {
        var v = Vector<double>.From([5]);

        var read = Assert.Throws<IndexOutOfRangeException>(() => v[index]);
        var write = Assert.Throws<IndexOutOfRangeException>(() => v[index] = 7);

        Assert.Equal($"Index {index} is outside a vector of length 1", read.Message);
        Assert.Equal(read.Message, write.Message);
        Assert.Equal(5, v[0]);
    }

    [Fact]
    public void ToString_WhenGivenAFewValues_ShowsAllOfThem()
    {
        Assert.Equal("[1, 2.5, 0.333333]", $"{Vector<double>.From([1, 2.5, 1.0 / 3])}");
        Assert.Equal("[]", $"{new Vector<double>(0)}");
    }

    [Fact]
    public void ToString_WhenAWholeNumberIsLong_KeepsItsDigits()
    {
        // as text with 6 digits, 1234567 is 1.23457E+06. 2^100 has 31 digits, so that one is shortened
        var values = Vector<double>.From([1234567, 1234567.5, Math.Pow(2, 100)]);

        Assert.Equal("[1234567, 1.23457E+06, 1.26765E+30]", $"{values}");
        Assert.Equal("[1234567, -1234567]", $"{Vector<int>.From([1234567, -1234567])}");
    }

    [Fact]
    public void ToString_WhenThereAreManyValues_ShowsTheEndsAndTheLength()
    {
        Assert.Equal("[0, 1, 2, ..., 18, 19, 20] (21 values)", $"{Vector<double>.Create(21, i => i)}");
        Assert.Equal($"[{string.Join(", ", Enumerable.Range(0, 20))}]", $"{Vector<double>.Create(20, i => i)}");
    }

    [Fact]
    public void ToString_WhenTheCultureHasADecimalComma_StillWritesAPoint()
    {
        var original = CultureInfo.CurrentCulture;
        try
        {
            // 1,5 and 2 would read as three values
            CultureInfo.CurrentCulture = new CultureInfo("de-DE");
            Assert.Equal("[1.5, 2]", $"{Vector<double>.From([1.5, 2])}");
        }
        finally
        {
            CultureInfo.CurrentCulture = original;
        }
    }

    [Fact]
    public void ToString_WhenADerivativeIsLong_ShortensItToo()
    {
        Assert.Equal("[3 (derivative 0.333333)]", $"{Vector<Dual>.From([new Dual(3, 1.0 / 3)])}");
    }

    [Fact]
    public void ToString_WhenValuesAreComplex_WritesThemAsDotNetDoes()
    {
        Assert.Equal("[<1; 2>, <0.333333; -1>]", $"{Vector<Complex>.From([new(1, 2), new(1.0 / 3, -1)])}");
    }
}
