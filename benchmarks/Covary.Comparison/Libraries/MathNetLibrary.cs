using MathNet.Numerics;
using MathNet.Numerics.Distributions;
using MathNet.Numerics.IntegralTransforms;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Factorization;
using MathNet.Numerics.LinearRegression;
using Complex = System.Numerics.Complex;

namespace Covary.Comparison.Libraries;

internal sealed class MathNetLibrary(string name, bool oneThread, bool useMkl) : Library(name)
{
    private Matrix<double> _square = null!;
    private Matrix<double> _positiveDefinite = null!;
    private Vector<double> _b = null!;
    private Cholesky<double> _cholesky = null!;
    private LU<double> _lu = null!;
    private Matrix<double> _x = null!;
    private Vector<double> _y = null!;
    private Complex[] _signal = null!;

    public override void Configure()
    {
        // its own default is one thread for each processor. MKL is told the number when it starts, so set this first
        Control.MaxDegreeOfParallelism = oneThread ? 1 : Environment.ProcessorCount;

        // it picks MKL by itself when the package is there, so ask for the managed code by name
        if (useMkl) Control.UseNativeMKL();
        else Control.UseManaged();
    }

    public override void LoadMatrices(double[,] square, double[,] positiveDefinite, double[] b)
    {
        _square = Matrix<double>.Build.DenseOfArray(square);
        _positiveDefinite = Matrix<double>.Build.DenseOfArray(positiveDefinite);
        _b = Vector<double>.Build.DenseOfArray(b);
        _cholesky = _positiveDefinite.Cholesky();
        _lu = _square.LU();
    }

    public override object Multiply() => _square * _positiveDefinite;
    public override object Cholesky() => _positiveDefinite.Cholesky();
    public override object Lu() => _square.LU();

    // thin and full are the same for a square matrix
    public override object Qr() => _square.QR(QRMethod.Thin);

    public override object SolveWithCholesky() => _cholesky.Solve(_b);
    public override object SolveWithLu() => _lu.Solve(_b);

    // saying that it is symmetric saves Math.NET from checking
    public override object SymmetricEigen() => _positiveDefinite.Evd(Symmetricity.Symmetric);
    public override object Svd() => _square.Svd(computeVectors: true);

    public override void LoadPoints(double[,] x, double[] y)
    {
        _x = Matrix<double>.Build.DenseOfArray(x);
        _y = Vector<double>.Build.DenseOfArray(y);
    }

    public override object Regression()
    {
        var design = _x.InsertColumn(0, Vector<double>.Build.Dense(_x.RowCount, 1));
        var coefficients = MultipleRegression.QR(design, _y);

        return (coefficients, _y - design * coefficients);
    }

    public override void LoadSignal(Complex[] signal) => _signal = signal;

    public override object Fourier()
    {
        // it works in place, so give it a copy, as the others make a new result
        var transform = _signal.ToArray();
        MathNet.Numerics.IntegralTransforms.Fourier.Forward(transform, FourierOptions.AsymmetricScaling);

        return transform;
    }

    public override double[] NormalSamples(int count)
    {
        // the generator that Covary gets
        var samples = new double[count];
        Normal.Samples(new Random(), samples, 0, 1);

        return samples;
    }

    public override double[] NormalProbabilities(double[] z)
    {
        var normal = new Normal(0, 1);
        var probabilities = new double[z.Length];
        for (var i = 0; i < z.Length; i++)
        {
            probabilities[i] = normal.CumulativeDistribution(z[i]);
        }

        return probabilities;
    }

    public override double[] Read(object answer) => answer switch
    {
        Matrix<double> matrix => matrix.ToRowMajorArray(),
        Vector<double> vector => vector.ToArray(),
        Complex[] transform => Flatten(transform),
        Cholesky<double> cholesky => Read(cholesky.Solve(_b)),
        LU<double> lu => Read(lu.Solve(_b)),
        QR<double> qr => Read(qr.Solve(_b)),

        // these come from the smallest to the largest
        Evd<double> eigen =>
        [
            .. eigen.EigenValues.Select(z => z.Real).Reverse(),
            .. Read(eigen.EigenVectors * eigen.D * eigen.EigenVectors.Transpose()),
        ],
        Svd<double> svd => [.. Read(svd.S), .. Read(svd.U * svd.W * svd.VT)],
        (Vector<double> coefficients, Vector<double> residuals) => [.. Read(coefficients), .. Read(residuals)],
        _ => throw new ArgumentException($"Unknown answer: {answer.GetType()}", nameof(answer)),
    };
}
