namespace Covary.Numerics.LinearAlgebra;

/// <summary>Finds which entries of a Cholesky factor L are not 0, row by row, before working them out.</summary>
/// <remarks>See Liu, "The role of elimination trees in sparse factorization" (1990).</remarks>
internal sealed class EliminationTree(int size)
{
    private const int None = -1;

    // the parent of column j is the first row below the diagonal where column j of L is not 0
    private readonly int[] _parents = Enumerable.Repeat(None, size).ToArray();

    // the last row that each column was found for
    private readonly int[] _foundFor = Enumerable.Repeat(None, size).ToArray();

    /// <summary>The columns j below k where l_{k,j} is not 0, in order. Ask for every row once, from the top.</summary>
    /// <param name="k">The row.</param>
    /// <param name="stored">The columns up to k where row k of A has an entry.</param>
    public List<int> FindRow(int k, IEnumerable<int> stored)
    {
        // l_{k,j} is not 0 where a_{k,j} is not. Then, for every i below j where l_{i,j} is not 0, the term
        // l_{k,j} * l_{i,j} fills l_{k,i} too. The first such i, the parent of j, is enough, because column i has all
        // the others as well. So climb from each stored column, until k or a column that was already found
        //
        // [ x . . . ]
        // [ . x . . ]     the parent of 0 is 2, and that of 1 and of 2 is 3
        // [ x . x . ]     row 3 of A stores only 0 and 1, but the climb from 0 also finds 2
        // [ x x + x ]
        var found = new List<int>();
        _foundFor[k] = k;
        foreach (var start in stored)
        {
            for (var j = start; _foundFor[j] != k; j = _parents[j])
            {
                found.Add(j);
                _foundFor[j] = k;
                if (_parents[j] == None) _parents[j] = k;
            }
        }

        found.Sort();
        return found;
    }
}
