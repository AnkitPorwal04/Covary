namespace Covary.Numerics.Tests.Distributions;

/// <summary>Always gives the same number, to test the ends of the range of NextDouble.</summary>
internal sealed class FixedRandom(double value) : Random
{
    /// <summary>The largest double below 1, and the largest that NextDouble can give.</summary>
    public static readonly double Largest = Math.BitDecrement(1.0);

    public override double NextDouble() => value;
}
