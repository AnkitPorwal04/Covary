namespace Covary.Numerics.Distributions;

/// <summary>Draws many values at once, for the distributions of one value.</summary>
internal static class RandomValues
{
    public static T[] Take<T>(Random random, int count, Func<Random, T> sample)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);

        var draws = new T[count];
        for (var i = 0; i < count; i++)
        {
            draws[i] = sample(random);
        }

        return draws;
    }
}
