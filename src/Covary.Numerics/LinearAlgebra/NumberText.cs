using System.Globalization;
using System.Numerics;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>What Vector and Matrix share when they write their values as text.</summary>
internal static class NumberText
{
    /// <summary>
    /// The value to 6 digits, or in full if it is a whole number without an exponent: 1234567, and not 1.23457E+06.
    /// It is the same in every culture, because a decimal comma would look like the comma between two values.
    /// </summary>
    public static string Format<T>(T value) where T : INumberBase<T>
    {
        var inFull = value.ToString(null, CultureInfo.InvariantCulture);

        return inFull.All(character => char.IsAsciiDigit(character) || character == '-')
            ? inFull
            : value.ToString("G6", CultureInfo.InvariantCulture);
    }

    /// <summary>Every index up to a limit. Above that the first 3 and the last 3, with null for the gap.</summary>
    public static int?[] IndicesToShow(int count, int limit) => count > limit
        ? [0, 1, 2, null, count - 3, count - 2, count - 1]
        : [.. Enumerable.Range(0, count).Select(i => (int?)i)];
}
