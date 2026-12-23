using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Signals;
using Complex = System.Numerics.Complex;

namespace Covary.Comparison.Libraries;

internal sealed class CovaryLibrary() : Library("Covary")
{
    private Matrix<double> _square = null!;
    private Matrix<double> _positiveDefinite = null!;
    private Vector<double> _b = null!;
    private Cholesky<double> _cholesky = null!;
    private Lu<double> _lu = null!;
    private Matrix<double> _x = null!;
    private double[] _y = null!;
    private Vector<Complex> _signal = null!;

    public override void LoadMatrices(double[,] square, double[,] positiveDefinite, double[] b)
    {
        _square = FromArray(square);
        _positiveDefinite = FromArray(positiveDefinite);
        _b = Vector<double>.From(b);
        _cholesky = Cholesky<double>.Factorize(_positiveDefinite);
        _lu = Lu<double>.Factorize(_square);
    }

    public override object Multiply() => _square * _positiveDefinite;
    public override object Cholesky() => Cholesky<double>.Factorize(_positiveDefinite);
    public override object Lu() => Lu<double>.Factorize(_square);
    public override object Qr() => Qr<double>.Factorize(_square);
    public override object SolveWithCholesky() => _cholesky.Solve(_b);
    public override object SolveWithLu() => _lu.Solve(_b);
    public override object SymmetricEigen() => SymmetricEigen<double>.Factorize(_positiveDefinite);
    public override object Svd() => Svd<double>.Factorize(_square);

    public override void LoadPoints(double[,] x, double[] y)
    {
        _x = FromArray(x);
        _y = y;
    }

    public override object Regression() => LinearRegression.Fit(_x, _y);

    public override void LoadSignal(Complex[] signal) => _signal = Vector<Complex>.From(signal);

    public override object Fourier() => FourierTransform.Forward(_signal);

    public override double[] NormalSamples(int count) => Normal.FromStandardDeviation(0, 1).Sample(new Random(), count);

    public override double[] NormalProbabilities(double[] z)
    {
        var normal = Normal.FromStandardDeviation(0, 1);
        var probabilities = new double[z.Length];
        for (var i = 0; i < z.Length; i++)
        {
            probabilities[i] = normal.CumulativeProbability(z[i]);
        }

        return probabilities;
    }

    public override double[] Read(object answer) => answer switch
    {
        Matrix<double> matrix => Entries(matrix),
        Vector<double> vector => vector.AsSpan().ToArray(),
        Vector<Complex> transform => Flatten(transform.AsSpan()),
        Cholesky<double> cholesky => Read(cholesky.Solve(_b)),
        Lu<double> lu => Read(lu.Solve(_b)),
        Qr<double> qr => Read(qr.SolveClosest(_b)),
        SymmetricEigen<double> eigen => [.. Read(eigen.Values), .. Rebuild(eigen.Vectors, eigen.Values, eigen.Vectors)],
        Svd<double> svd => [.. Read(svd.Values), .. Rebuild(svd.LeftVectors, svd.Values, svd.RightVectors)],
        LinearRegression line => [line.Intercept, .. Read(line.Slopes), .. Read(line.Residuals)],
        _ => throw new ArgumentException($"Unknown answer: {answer.GetType()}", nameof(answer)),
    };

    private static double[] Rebuild(Matrix<double> left, Vector<double> values, Matrix<double> right)
    {
        var scaled = Matrix<double>.Create(left.Rows, left.Columns, (i, k) => left[i, k] * values[k]);

        return Entries(scaled * right.Transpose());
    }

    private static double[] Entries(Matrix<double> matrix) =>
        [.. Enumerable.Range(0, matrix.Rows).SelectMany(i => matrix.Row(i).ToArray())];

    private static Matrix<double> FromArray(double[,] entries) =>
        Matrix<double>.Create(entries.GetLength(0), entries.GetLength(1), (i, j) => entries[i, j]);
}
