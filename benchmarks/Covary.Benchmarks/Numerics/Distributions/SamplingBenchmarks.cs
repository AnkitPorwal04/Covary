using BenchmarkDotNet.Attributes;
using Covary.Numerics.Distributions;

namespace Covary.Benchmarks.Numerics.Distributions;

/// <summary>Drawing normal values, one at a time and many in one call.</summary>
public class SamplingBenchmarks
{
    private readonly Normal _normal = Normal.FromStandardDeviation(3, 2);
    private readonly Random _random = new(1);

    [Benchmark]
    public double NormalOnce() => _normal.Sample(_random);

    [Benchmark]
    public double[] NormalMany() => _normal.Sample(_random, 10_000);
}
