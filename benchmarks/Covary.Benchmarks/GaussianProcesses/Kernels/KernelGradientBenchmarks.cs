using BenchmarkDotNet.Attributes;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.GaussianProcesses.Kernels;

[MemoryDiagnoser]
public class KernelGradientBenchmarks
{
    private readonly Kernel _rbf = new Rbf(1.1, 2);
    private readonly Kernel _sum = new Rbf(1.1, 2) + new Matern32(0.8, 1.3);
    private readonly Kernel _product = new Rbf(1.1, 2) * new Matern32(0.8, 1.3);
    private readonly Kernel _nested = new Rbf(1.1, 2) + new Matern32(0.8, 1.3) * new Matern52(2.1, 0.7);

    [Benchmark]
    public Vector<double> Single() => _rbf.Gradient(-0.3, 0.9);

    [Benchmark]
    public Vector<double> Sum() => _sum.Gradient(-0.3, 0.9);

    [Benchmark]
    public Vector<double> Product() => _product.Gradient(-0.3, 0.9);

    [Benchmark]
    public Vector<double> Nested() => _nested.Gradient(-0.3, 0.9);
}
