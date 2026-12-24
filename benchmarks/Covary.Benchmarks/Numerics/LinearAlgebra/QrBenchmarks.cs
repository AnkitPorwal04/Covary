using BenchmarkDotNet.Attributes;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.Numerics.LinearAlgebra;

/// <summary>Factorising a square matrix, and a tall one as in a regression with 5 inputs.</summary>
public class QrBenchmarks
{
    private Matrix<double> _square = null!;
    private Matrix<double> _tall = null!;

    [Params(32, 256)]
    public int Columns { get; set; }

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(1);
        _square = Matrix<double>.Create(Columns, Columns, (_, _) => 2 * random.NextDouble() - 1);
        _tall = Matrix<double>.Create(200 * Columns, 5, (_, _) => 10 * random.NextDouble());
    }

    [Benchmark]
    public Qr<double> FactorizeSquare() => Qr<double>.Factorize(_square);

    [Benchmark]
    public Qr<double> FactorizeTall() => Qr<double>.Factorize(_tall);
}
