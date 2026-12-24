using BenchmarkDotNet.Attributes;

namespace Covary.Comparison.Distributions;

public class NormalComparison : Comparison
{
    private double[] _z = null!;

    [Params(100_000)]
    public int Size { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Library.Configure();
        _z = Inputs.Values(Size, -6, 6);
    }

    [Benchmark(Description = "Normal samples")]
    public double[] Samples() => Library.NormalSamples(Size);

    [Benchmark(Description = "Normal cumulative probabilities")]
    public double[] Probabilities() => Library.NormalProbabilities(_z);
}
