using BenchmarkDotNet.Attributes;

namespace Covary.Comparison.LinearAlgebra;

public class SpectrumComparison : Comparison
{
    // no 1024: the Jacobi method in Covary takes too long there to repeat it
    [Params(32, 128, 512)]
    public int Size { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        Library.Configure();
        Library.LoadMatrices(Inputs.Square(Size), Inputs.PositiveDefinite(Size), Inputs.Values(Size, -1, 1));
    }

    [Benchmark(Description = "Symmetric eigenvalues and vectors")]
    public object SymmetricEigen() => Library.SymmetricEigen();

    [Benchmark(Description = "Singular values and vectors")]
    public object Svd() => Library.Svd();
}
