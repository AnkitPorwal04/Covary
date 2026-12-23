using System.Numerics;

namespace Covary.Comparison;

/// <summary>The numbers that every library is given. The seeds are fixed, so each run has the same ones.</summary>
internal static class Inputs
{
    /// <summary>Entries between -1 and 1, with no pattern that a library could use.</summary>
    public static double[,] Square(int size)
    {
        var random = new Random(1);
        var a = new double[size, size];
        for (var i = 0; i < size; i++)
        {
            for (var j = 0; j < size; j++)
            {
                a[i, j] = Between(random, -1, 1);
            }
        }

        return a;
    }

    /// <summary>A symmetric, positive definite matrix, for Cholesky and the eigenvalues.</summary>
    public static double[,] PositiveDefinite(int size)
    {
        // entries between -1 and 1 have a variance of 1/3. By Wigner's semicircle law, the eigenvalues of a large
        // symmetric matrix of them lie within about 2 * root(size / 3) = 1.15 * root(size) of 0
        // so adding 2 * root(size) to the diagonal makes them all positive, and still spreads them out
        var a = Square(size);
        for (var i = 0; i < size; i++)
        {
            for (var j = 0; j < i; j++)
            {
                a[j, i] = a[i, j];
            }

            a[i, i] += 2 * Math.Sqrt(size);
        }

        return a;
    }

    public static double[] Values(int count, double from, double to)
    {
        var random = new Random(2);

        return Enumerable.Range(0, count).Select(_ => Between(random, from, to)).ToArray();
    }

    public static Complex[] Signal(int length)
    {
        var random = new Random(3);

        return Enumerable.Range(0, length)
            .Select(_ => new Complex(Between(random, -1, 1), Between(random, -1, 1)))
            .ToArray();
    }

    /// <summary>Points on y = 1 + 2 * x0 + 3 * x1 + ..., with noise between -1 and 1 in y.</summary>
    public static (double[,] X, double[] Y) Points(int count, int inputs)
    {
        var random = new Random(4);
        var x = new double[count, inputs];
        var y = new double[count];
        for (var i = 0; i < count; i++)
        {
            y[i] = 1 + Between(random, -1, 1);
            for (var j = 0; j < inputs; j++)
            {
                x[i, j] = Between(random, 0, 10);
                y[i] += (j + 2) * x[i, j];
            }
        }

        return (x, y);
    }

    private static double Between(Random random, double from, double to) => from + (to - from) * random.NextDouble();
}
