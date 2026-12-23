using Tuna.LinearAlgebra;
using Tuna.RandomSource;
using Tuna.Statistics.Distributions;
using Complex = System.Numerics.Complex;

namespace Covary.Comparison.Libraries;

internal sealed class TunaLibrary(string name, bool oneThread) : Library(name)
{
    // one for each core
    private static readonly int DefaultThreads;

    private Matrix<double> _square = null!;
    private Matrix<double> _positiveDefinite = null!;
    private Vector<double> _b = null!;
    private CholeskyDecomposition _cholesky = null!;
    private LuDecomposition _lu = null!;
    private Matrix<double> _x = null!;
    private Vector<double> _y = null!;
    private Vector<Complex> _signal = null!;

    // runs before the first library is made, where a field initializer could wait until one of them had set 1 thread
    static TunaLibrary() => DefaultThreads = LinearAlgebraSettings.MaxDegreeOfParallelism;

    public override void Configure()
    {
        LinearAlgebraSettings.MaxDegreeOfParallelism = oneThread ? 1 : DefaultThreads;
    }

    public override void LoadMatrices(double[,] square, double[,] positiveDefinite, double[] b)
    {
        _square = new Matrix<double>(square);
        _positiveDefinite = new Matrix<double>(positiveDefinite);
        _b = new Vector<double>(b);
        _cholesky = CholeskyDecomposition.Compute(_positiveDefinite);
        _lu = LuDecomposition.Compute(_square);
    }

    public override object Multiply() => _square * _positiveDefinite;
    public override object Cholesky() => CholeskyDecomposition.Compute(_positiveDefinite);
    public override object Lu() => LuDecomposition.Compute(_square);

    // ComputeFactors would put off making Q until it is read, and the others make it at once
    public override object Qr() => QrDecomposition.Compute(_square);

    public override object SolveWithCholesky() => _cholesky.Solve(_b);
    public override object SolveWithLu() => _lu.Solve(_b);
    public override object SymmetricEigen() =>
        SymmetricEigenDecomposition.Compute(_positiveDefinite, computeVectors: true);
    public override object Svd() => SingularValueDecomposition.Compute(_square, computeVectors: true);

    public override void LoadPoints(double[,] x, double[] y)
    {
        _x = new Matrix<double>(x);
        _y = new Vector<double>(y);
    }

    public override object Regression()
    {
        // it has no regression, so this is the shortest way to one
        var design = new Matrix<double>(_x.Rows, _x.Columns + 1);
        design[.., ..1].Fill(1);
        _x.AsMatrixSpan().CopyTo(design[.., 1..]);
        var coefficients = QrDecomposition.ComputeFactors(design, overwriteInput: false).Solve(_y);

        return (coefficients, _y - design * coefficients);
    }

    public override void LoadSignal(Complex[] signal) => _signal = new Vector<Complex>(signal);

    public override object Fourier() => Tuna.SignalProcessing.Fourier.Forward(_signal);

    public override double[] NormalSamples(int count)
    {
        // it does not take a System.Random, so this is its own generator
        var samples = new double[count];
        new NormalDistribution(0, 1).Sample(new Pcg64DxsmRandom(), samples);

        return samples;
    }

    public override double[] NormalProbabilities(double[] z)
    {
        var normal = new NormalDistribution(0, 1);
        var probabilities = new double[z.Length];
        for (var i = 0; i < z.Length; i++)
        {
            probabilities[i] = normal.Cdf(z[i]);
        }

        return probabilities;
    }

    public override double[] Read(object answer) => answer switch
    {
        Matrix<double> matrix => Entries(matrix),
        Vector<double> vector => vector.ToArray(),
        Vector<Complex> transform => Flatten(transform.AsSpan()),
        CholeskyDecomposition cholesky => Read(cholesky.Solve(_b)),
        LuDecomposition lu => Read(lu.Solve(_b)),
        QrDecomposition qr => Read(qr.Solve(_b)),

        // the vectors are only null if they were not asked for. The eigenvalues come from the smallest to the largest
        SymmetricEigenDecomposition eigen =>
            [.. eigen.Values.Reverse(), .. Rebuild(eigen.Vectors!, eigen.Values, eigen.Vectors!)],
        SingularValueDecomposition svd => [.. svd.Values, .. Rebuild(svd.U!, svd.Values, svd.V!)],
        (Vector<double> coefficients, Vector<double> residuals) => [.. Read(coefficients), .. Read(residuals)],
        _ => throw new ArgumentException($"Unknown answer: {answer.GetType()}", nameof(answer)),
    };

    private static double[] Rebuild(Matrix<double> left, ReadOnlySpan<double> values, Matrix<double> right) =>
        Entries(left * Matrix<double>.FromDiagonal(values) * right.T);

    // it stores columns, and the others are read by rows
    private static double[] Entries(Matrix<double> matrix) => matrix.T.ToMatrix().AsSpan().ToArray();
}
