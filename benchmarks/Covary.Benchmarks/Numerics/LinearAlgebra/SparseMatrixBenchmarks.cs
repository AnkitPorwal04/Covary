using BenchmarkDotNet.Attributes;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Benchmarks.Numerics.LinearAlgebra;

/// <summary>A hot plate of 300 by 300 points: 90,000 rows with at most 5 entries in each.</summary>
[MemoryDiagnoser]
public class SparseMatrixBenchmarks
{
    private const int Side = 300;
    private const int Points = Side * Side;

    private readonly List<(int Row, int Column, double Value)> _entries = [];
    private SparseMatrix<double> _plate = null!;
    private SparseCholesky<double> _factors = null!;
    private Vector<double> _heat = null!;

    [GlobalSetup]
    public void Setup()
    {
        for (var i = 0; i < Points; i++)
        {
            _entries.Add((i, i, 4));
            if (i % Side > 0) _entries.AddRange([(i, i - 1, -1), (i - 1, i, -1)]);
            if (i >= Side) _entries.AddRange([(i, i - Side, -1), (i - Side, i, -1)]);
        }

        _plate = Create();
        _factors = Factorize();
        _heat = Vector<double>.Create(Points, _ => 1);
    }

    [Benchmark]
    public SparseMatrix<double> Create() => SparseMatrix<double>.Create(Points, Points, _entries);

    [Benchmark]
    public Vector<double> Multiply() => _plate * _heat;

    /// <summary>Takes 550 steps, with one product each.</summary>
    [Benchmark]
    public LinearSolution<double> Solve() =>
        new ConjugateGradient<double>(1e-8, 2000).Solve(x => _plate * x, _heat);

    [Benchmark]
    public SparseCholesky<double> Factorize() => SparseCholesky<double>.Factorize(_plate);

    /// <summary>The same matrix, without the use of its symmetry.</summary>
    [Benchmark]
    public SparseLu<double> FactorizeAsLu() => SparseLu<double>.Factorize(_plate);

    [Benchmark]
    public Vector<double> SolveDirectly() => _factors.Solve(_heat);

    /// <summary>The first 100 steps for the same matrix, where most of the time goes to the vectors it keeps.</summary>
    [Benchmark]
    public LinearSolution<double> SolveWithGmres() => new Gmres<double>(1e-8, 100).Solve(x => _plate * x, _heat);
}
