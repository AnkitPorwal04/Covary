using System.Numerics;
using System.Runtime.InteropServices;

namespace Covary.Comparison.Libraries;

/// <summary>
/// One library, called the way its own documentation shows. Loading puts the input into the library's own types, and is
/// never timed. No method may change what was loaded.
/// </summary>
public abstract class Library(string name)
{
    /// <summary>
    /// The rivals with one thread, and with as many as they choose, because Covary only ever uses one.
    /// Each benchmark has a process of its own, so the settings of one cannot reach another.
    /// </summary>
    public static IEnumerable<Library> All()
    {
        yield return new CovaryLibrary();
        yield return new MathNetLibrary("Math.NET, 1 thread", oneThread: true, useMkl: false);
        yield return new MathNetLibrary("Math.NET, default", oneThread: false, useMkl: false);
        yield return new TunaLibrary("Tuna, 1 thread", oneThread: true);
        yield return new TunaLibrary("Tuna, default", oneThread: false);

        // the project file reads the same variable, and adds the package
        if (Environment.GetEnvironmentVariable("COVARY_COMPARE_MKL") != "true") yield break;

        yield return new MathNetLibrary("Math.NET with MKL, 1 thread", oneThread: true, useMkl: true);
        yield return new MathNetLibrary("Math.NET with MKL, default", oneThread: false, useMkl: true);
    }

    public override string ToString() => name;

    /// <summary>Applies the library's settings for the whole process, such as its number of threads.</summary>
    public virtual void Configure()
    {
    }

    /// <summary>Loads two square matrices of one size, the second positive definite, and a right-hand side.</summary>
    public abstract void LoadMatrices(double[,] square, double[,] positiveDefinite, double[] b);

    public abstract object Multiply();
    public abstract object Cholesky();
    public abstract object Lu();

    /// <summary>Has to give Q as well as R.</summary>
    public abstract object Qr();

    /// <summary>Solves with a factorisation that was made while loading.</summary>
    public abstract object SolveWithCholesky();

    /// <inheritdoc cref="SolveWithCholesky" />
    public abstract object SolveWithLu();

    /// <summary>Has to give the vectors as well as the values.</summary>
    public abstract object SymmetricEigen();

    /// <inheritdoc cref="SymmetricEigen" />
    public abstract object Svd();

    /// <summary>Loads points with one row of x for each, and no column of ones.</summary>
    public abstract void LoadPoints(double[,] x, double[] y);

    /// <summary>Has to give the intercept, the slopes and the residuals, from a QR factorisation.</summary>
    public abstract object Regression();

    public abstract void LoadSignal(Complex[] signal);

    /// <summary>Has to leave the signal as it was, and not scale the result.</summary>
    public abstract object Fourier();

    /// <summary>Draws from a normal with a mean of 0 and a variance of 1.</summary>
    public abstract double[] NormalSamples(int count);

    /// <summary>The probability of each z or less, for the same normal.</summary>
    public abstract double[] NormalProbabilities(double[] z);

    /// <summary>
    /// Turns any answer from above into numbers that do not depend on how the library stores it. Cholesky, LU and QR
    /// become the solution of A * x = b. Eigenvectors and singular vectors are multiplied back into the matrix, because
    /// their signs are free.
    /// </summary>
    public abstract double[] Read(object answer);

    protected static double[] Flatten(ReadOnlySpan<Complex> transform) =>
        MemoryMarshal.Cast<Complex, double>(transform).ToArray();
}
