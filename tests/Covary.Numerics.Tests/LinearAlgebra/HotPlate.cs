using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.LinearAlgebra;

internal static class HotPlate
{
    /// <summary>A square of side * side points, where row i is 4 * t_i - (the t of each neighbour).</summary>
    public static SparseMatrix<double> Plate(int side)
    {
        var points = side * side;
        var entries = new List<(int, int, double)>();
        for (var i = 0; i < points; i++)
        {
            entries.Add((i, i, 4));
            if (i % side > 0) entries.AddRange([(i, i - 1, -1), (i - 1, i, -1)]);
            if (i >= side) entries.AddRange([(i, i - side, -1), (i - side, i, -1)]);
        }

        return SparseMatrix<double>.Create(points, points, entries);
    }
}
