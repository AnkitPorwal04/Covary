using BenchmarkDotNet.Attributes;
using Covary.Numerics.SpecialFunctions;

namespace Covary.Benchmarks.Numerics.SpecialFunctions;

public class ErrorFunctionBenchmarks
{
    [Params(1, 1.25, 2, 5)]
    public double X { get; set; }

    [Benchmark]
    public double Erfc() => ErrorFunction.Erfc(X);
}
