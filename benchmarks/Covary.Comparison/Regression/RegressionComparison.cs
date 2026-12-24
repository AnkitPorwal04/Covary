using BenchmarkDotNet.Attributes;

namespace Covary.Comparison.Regression;

public class RegressionComparison : Comparison
{
    public const int InputCount = 5;

    /// <summary>The number of points.</summary>
    [Params(1_000, 100_000)]
    public int Size { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var (x, y) = Inputs.Points(Size, InputCount);
        Library.Configure();
        Library.LoadPoints(x, y);
    }

    [Benchmark(Description = "Linear regression, 5 inputs")]
    public object Regression() => Library.Regression();
}
