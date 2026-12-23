using System.Globalization;
using System.Numerics;

namespace Covary.Numerics.Calculus;

// what INumberBase asks for beyond the arithmetic, so that vectors and matrices can hold a Dual. Questions about a
// number are answered from its value, like the comparisons
public readonly partial struct Dual
{
    static Dual INumberBase<Dual>.Zero => 0;
    static Dual INumberBase<Dual>.One => 1;
    static Dual IAdditiveIdentity<Dual, Dual>.AdditiveIdentity => 0;
    static Dual IMultiplicativeIdentity<Dual, Dual>.MultiplicativeIdentity => 1;
    static int INumberBase<Dual>.Radix => 2;

    static Dual IUnaryPlusOperators<Dual, Dual>.operator +(Dual x) => x;
    static Dual IIncrementOperators<Dual>.operator ++(Dual x) => x + 1;
    static Dual IDecrementOperators<Dual>.operator --(Dual x) => x - 1;

    static bool INumberBase<Dual>.IsCanonical(Dual x) => true;
    static bool INumberBase<Dual>.IsComplexNumber(Dual x) => false;
    static bool INumberBase<Dual>.IsEvenInteger(Dual x) => double.IsEvenInteger(x.Value);
    static bool INumberBase<Dual>.IsFinite(Dual x) => double.IsFinite(x.Value);
    static bool INumberBase<Dual>.IsImaginaryNumber(Dual x) => false;
    static bool INumberBase<Dual>.IsInfinity(Dual x) => double.IsInfinity(x.Value);
    static bool INumberBase<Dual>.IsInteger(Dual x) => double.IsInteger(x.Value);
    static bool INumberBase<Dual>.IsNaN(Dual x) => double.IsNaN(x.Value);
    static bool INumberBase<Dual>.IsNegative(Dual x) => double.IsNegative(x.Value);
    static bool INumberBase<Dual>.IsNegativeInfinity(Dual x) => double.IsNegativeInfinity(x.Value);
    static bool INumberBase<Dual>.IsNormal(Dual x) => double.IsNormal(x.Value);
    static bool INumberBase<Dual>.IsOddInteger(Dual x) => double.IsOddInteger(x.Value);
    static bool INumberBase<Dual>.IsPositive(Dual x) => double.IsPositive(x.Value);
    static bool INumberBase<Dual>.IsPositiveInfinity(Dual x) => double.IsPositiveInfinity(x.Value);
    static bool INumberBase<Dual>.IsRealNumber(Dual x) => double.IsRealNumber(x.Value);
    static bool INumberBase<Dual>.IsSubnormal(Dual x) => double.IsSubnormal(x.Value);
    static bool INumberBase<Dual>.IsZero(Dual x) => x.Value == 0;

    static Dual INumberBase<Dual>.MaxMagnitude(Dual a, Dual b) =>
        Choose(double.MaxMagnitude(a.Value, b.Value), a, b);

    static Dual INumberBase<Dual>.MaxMagnitudeNumber(Dual a, Dual b) =>
        Choose(double.MaxMagnitudeNumber(a.Value, b.Value), a, b);

    static Dual INumberBase<Dual>.MinMagnitude(Dual a, Dual b) =>
        Choose(double.MinMagnitude(a.Value, b.Value), a, b);

    static Dual INumberBase<Dual>.MinMagnitudeNumber(Dual a, Dual b) =>
        Choose(double.MinMagnitudeNumber(a.Value, b.Value), a, b);

    // ----- conversions ------

    // any number that converts to a double becomes a constant

    static bool INumberBase<Dual>.TryConvertFromChecked<TOther>(TOther value, out Dual result)
    {
        result = double.CreateChecked(value);
        return true;
    }

    static bool INumberBase<Dual>.TryConvertFromSaturating<TOther>(TOther value, out Dual result)
    {
        result = double.CreateSaturating(value);
        return true;
    }

    static bool INumberBase<Dual>.TryConvertFromTruncating<TOther>(TOther value, out Dual result)
    {
        result = double.CreateTruncating(value);
        return true;
    }

    // the other way would lose the derivative without a word, so refuse. Value says what is meant

    static bool INumberBase<Dual>.TryConvertToChecked<TOther>(Dual value, out TOther result)
    {
        result = default!;
        return false;
    }

    static bool INumberBase<Dual>.TryConvertToSaturating<TOther>(Dual value, out TOther result)
    {
        result = default!;
        return false;
    }

    static bool INumberBase<Dual>.TryConvertToTruncating<TOther>(Dual value, out TOther result)
    {
        result = default!;
        return false;
    }

    // ----- text ------

    string IFormattable.ToString(string? format, IFormatProvider? provider) =>
        $"{Value.ToString(format, provider)} (derivative {Derivative.ToString(format, provider)})";

    bool ISpanFormattable.TryFormat(
        Span<char> destination, out int charsWritten, ReadOnlySpan<char> format, IFormatProvider? provider) =>
        destination.TryWrite($"{((IFormattable)this).ToString(format.ToString(), provider)}", out charsWritten);

    // text holds a plain number, which is a constant

    static Dual IParsable<Dual>.Parse(string s, IFormatProvider? provider) => double.Parse(s, provider);

    static Dual ISpanParsable<Dual>.Parse(ReadOnlySpan<char> s, IFormatProvider? provider) =>
        double.Parse(s, provider);

    static Dual INumberBase<Dual>.Parse(string s, NumberStyles style, IFormatProvider? provider) =>
        double.Parse(s, style, provider);

    static Dual INumberBase<Dual>.Parse(ReadOnlySpan<char> s, NumberStyles style, IFormatProvider? provider) =>
        double.Parse(s, style, provider);

    static bool IParsable<Dual>.TryParse(string? s, IFormatProvider? provider, out Dual result) =>
        TryParse(s, NumberStyles.Float | NumberStyles.AllowThousands, provider, out result);

    static bool ISpanParsable<Dual>.TryParse(ReadOnlySpan<char> s, IFormatProvider? provider, out Dual result) =>
        TryParse(s, NumberStyles.Float | NumberStyles.AllowThousands, provider, out result);

    static bool INumberBase<Dual>.TryParse(
        string? s, NumberStyles style, IFormatProvider? provider, out Dual result) =>
        TryParse(s, style, provider, out result);

    static bool INumberBase<Dual>.TryParse(
        ReadOnlySpan<char> s, NumberStyles style, IFormatProvider? provider, out Dual result) =>
        TryParse(s, style, provider, out result);

    private static bool TryParse(ReadOnlySpan<char> s, NumberStyles style, IFormatProvider? provider, out Dual result)
    {
        var isNumber = double.TryParse(s, style, provider, out var value);
        result = value;
        return isNumber;
    }
}
