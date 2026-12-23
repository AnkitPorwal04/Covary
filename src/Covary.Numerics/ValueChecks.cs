using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Covary.Numerics;

/// <summary>The checks a method makes on its arguments. The name is that of the parameter.</summary>
internal static class ValueChecks
{
    /// <summary>Whether the caller left the list out, or wrote [] or null.</summary>
    public static bool IsLeftOut<T>(ReadOnlySpan<T> list)
    {
        // not IsEmpty, which is also true for an array that is empty by accident, such as a filter that found nothing
        // that one points at an array, and a list that was left out points at nothing
        return Unsafe.IsNullRef(ref MemoryMarshal.GetReference(list));
    }

    public static void CheckFinite(double value, string name)
    {
        if (!double.IsFinite(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be finite");
    }

    public static void CheckNotNaN(double value, string name)
    {
        if (double.IsNaN(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be a number");
    }

    public static void CheckPositive<T>(T value, string name) where T : INumber<T>
    {
        if (!T.IsFinite(value) || value <= T.Zero)
        {
            var hint = value == T.Zero ? ". In C#, 1 / 10 is 0, so write 1 / 10.0" : "";
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be finite and above 0{hint}");
        }
    }

    public static void CheckNotNegative<T>(T value, string name) where T : INumber<T>
    {
        if (!T.IsFinite(value) || value < T.Zero)
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be finite and at least 0");
    }

    public static void CheckInsideZeroToOne(double value, string name)
    {
        if (value is not (> 0 and < 1))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be above 0 and below 1, such as 0.95");
    }

    public static void CheckFromZeroToOne(double value, string name)
    {
        if (value is not (>= 0 and <= 1))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be from 0 to 1");
    }

    public static void CheckFromZeroToBelowOne(double value, string name)
    {
        if (value is not (>= 0 and < 1))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be at least 0 and below 1");
    }

    public static void CheckFinite<T>(ReadOnlySpan<T> values, string name) where T : INumberBase<T>
    {
        for (var i = 0; i < values.Length; i++)
        {
            if (!T.IsFinite(values[i]))
                throw new ArgumentException($"{name}[{i}] is {values[i]}, but must be finite", name);
        }
    }

    /// <summary>Checks that there is at least one value, and that all of them are finite.</summary>
    public static void CheckValues<T>(ReadOnlySpan<T> values, string name) where T : INumberBase<T>
    {
        if (values.IsEmpty) throw new ArgumentException("At least one value is required", name);
        CheckFinite(values, name);
    }

    public static void CheckPositive<T>(ReadOnlySpan<T> values, string name) where T : INumber<T>
    {
        for (var i = 0; i < values.Length; i++)
        {
            if (values[i] <= T.Zero)
                throw new ArgumentException($"{name}[{i}] is {values[i]}, but must be above 0", name);
        }
    }

    public static void CheckNotNegative<T>(ReadOnlySpan<T> values, string name) where T : INumber<T>
    {
        for (var i = 0; i < values.Length; i++)
        {
            if (values[i] < T.Zero)
                throw new ArgumentException($"{name}[{i}] is {values[i]}, but must be at least 0", name);
        }
    }

    /// <summary>Checks a frequency that samples at this rate can hold, and the rate itself.</summary>
    public static void CheckCutoff(double cutoff, double sampleRate, string name)
    {
        CheckPositive(sampleRate, nameof(sampleRate));
        CheckPositive(cutoff, name);
        if (cutoff >= sampleRate / 2)
            throw new ArgumentOutOfRangeException(
                name, cutoff, $"{name} must be below half the sample rate, {sampleRate / 2}");
    }

    /// <summary>Checks the places on an axis where values are given: at least two, finite and increasing.</summary>
    public static void CheckPlaces(ReadOnlySpan<double> places, string name)
    {
        if (places.Length < 2) throw new ArgumentException("At least two points are required", name);
        CheckFinite(places, name);
        for (var i = 1; i < places.Length; i++)
        {
            if (places[i] <= places[i - 1])
                throw new ArgumentException(
                    $"{name}[{i}] is {places[i]}, but must be more than {places[i - 1]}", name);
        }
    }

    /// <summary>
    /// Checks the points (x[i], y[i]) that a curve must go through: at least two, all finite, and with increasing x.
    /// </summary>
    public static void CheckPoints(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        CheckPlaces(x, nameof(x));
        if (y.Length != x.Length)
            throw new ArgumentException($"Expected {x.Length} values, but got {y.Length}", nameof(y));
        CheckFinite(y, nameof(y));
    }
}
