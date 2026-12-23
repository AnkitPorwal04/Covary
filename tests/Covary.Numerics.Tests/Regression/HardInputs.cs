using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.Regression;

/// <summary>Inputs on which a search for the most likely curve can go wrong.</summary>
internal static class HardInputs
{
    /// <summary>8 to 27 points with 1 to 3 inputs. There are five kinds, from 0 to 4.</summary>
    public static Matrix<double> Draw(int kind, Random random)
    {
        var normal = Normal.FromStandardDeviation(0, 1);
        double Normal01() => normal.Sample(random);

        var x = new Matrix<double>(8 + random.Next(20), 1 + random.Next(3));
        for (var i = 0; i < x.Rows; i++)
        {
            for (var j = 0; j < x.Columns; j++)
            {
                x[i, j] = kind switch
                {
                    0 => Normal01() / Normal01(), // some values far away
                    1 => Math.Exp(3 * Normal01()), // skewed
                    2 => j == 0 ? Normal01() : random.Next(2), // groups
                    3 => j == 0 ? Normal01() : x[i, 0] + 1e-6 * Normal01(), // almost equal
                    _ => Normal01() * Math.Pow(10, 12 * j - 9) // units from 1e-9 to 1e15
                };
            }
        }

        return x;
    }
}
