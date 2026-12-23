using System.Numerics;

namespace Covary.Numerics.LinearAlgebra;

/// <summary>
/// The minimum degree method: an order for eliminating the unknowns that keeps the factors of a sparse matrix sparse.
/// </summary>
/// <remarks>
/// To find the best order of all is NP-hard, so this takes the best next step each time. See Amestoy, Davis and Duff,
/// "An approximate minimum degree ordering algorithm" (1996).
/// </remarks>
internal sealed class MinimumDegree
{
    // eliminating v puts the rest of its equation into those of its neighbours, so each of them is then linked to all
    // the others: they form a clique. New links are new entries in the factor, so always eliminate an unknown with the
    // fewest neighbours, which is its degree. If 0 is linked to 1, 2 and 3, taking 0 first links those three to each
    // other, and taking it last adds nothing
    private readonly HashSet<int>[] _links;

    // a clique of 500 has 125,000 links, so store its members instead. Clique v is the one that eliminating v made
    private readonly List<int>[] _cliques;
    private readonly List<int>[] _cliquesOf;

    // how many members each older clique shares with the new one, and 0 between steps
    private readonly int[] _shared;

    // an unknown whose degree changes is pushed again, and its old place is skipped later
    // among equals, the last one pushed is near what was just eliminated, which suits a grid
    private readonly int[] _degrees;
    private readonly Stack<int>[] _byDegree;
    private int _lowest;

    private MinimumDegree(HashSet<int>[] links)
    {
        _links = links;
        _cliques = new List<int>[links.Length];
        _cliquesOf = Array.ConvertAll(links, _ => new List<int>());
        _shared = new int[links.Length];
        _degrees = Array.ConvertAll(links, neighbours => neighbours.Count);
        _byDegree = Array.ConvertAll(links, _ => new Stack<int>());
        for (var v = 0; v < links.Length; v++) _byDegree[_degrees[v]].Push(v);
    }

    /// <summary>Gives the unknowns in the order to eliminate them, with each pivot on the diagonal.</summary>
    public static int[] FindOrder<T>(SparseMatrix<T> a) where T : INumberBase<T>
    {
        // eliminating v changes the equation of u if it contains v, and the equation of v then brings in its unknowns
        // so link u and v if either equation contains the other. In a symmetric matrix, both do
        var links = Enumerable.Range(0, a.Rows).Select(_ => new HashSet<int>()).ToArray();
        foreach (var (row, column, _) in a.Entries)
        {
            if (row == column) continue;

            links[row].Add(column);
            links[column].Add(row);
        }

        return FindOrder(links);
    }

    /// <param name="links">The neighbours of each unknown: the others in its equation. This uses them up.</param>
    private static int[] FindOrder(HashSet<int>[] links)
    {
        // a hub, with links to very many others, would be updated in nearly every step, which takes time n^2. It comes
        // near the end in any case, so leave it out and put it last. 10 * root(n) links is the usual limit
        var most = 10 * Math.Sqrt(links.Length);
        var hubs = Enumerable.Range(0, links.Length).Where(v => links[v].Count > most).ToHashSet();
        foreach (var hub in hubs)
        {
            foreach (var u in links[hub]) links[u].Remove(hub);
            links[hub].Clear();
        }

        var graph = new MinimumDegree(links);
        var order = new int[links.Length];
        for (var k = 0; k < order.Length; k++)
        {
            order[k] = graph.TakeLowest();
            graph.Eliminate(order[k]);
        }

        return [.. order.OrderBy(hubs.Contains)]; // the others keep their order, as false comes before true
    }

    private int TakeLowest()
    {
        while (true)
        {
            if (!_byDegree[_lowest].TryPop(out var v)) _lowest++;
            else if (_degrees[v] == _lowest) return v;
        }
    }

    private void Eliminate(int v)
    {
        // the new clique takes the place of the older ones that v was in
        var members = _links[v];
        foreach (var clique in _cliquesOf[v])
        {
            members.UnionWith(_cliques[clique]);
            _cliques[clique] = [];
        }

        members.Remove(v);
        _cliques[v] = [.. members];
        _degrees[v] = -1;

        foreach (var u in members)
        {
            foreach (var clique in _cliquesOf[u]) _shared[clique]++;
        }

        foreach (var u in members)
        {
            // the new clique has these links now, and those of any older clique that lies inside it
            var links = _links[u];
            links.RemoveWhere(other => other == v || members.Contains(other));
            _cliquesOf[u].RemoveAll(clique => _cliques[clique].Count <= _shared[clique]);

            // counts a neighbour twice if two older cliques have it, because the exact degree takes far longer to find
            var others = _cliquesOf[u].Sum(clique => _cliques[clique].Count - _shared[clique]);
            UpdateDegree(u, Math.Min(links.Count + members.Count - 1 + others, _links.Length - 1));
        }

        foreach (var u in members)
        {
            foreach (var clique in _cliquesOf[u]) _shared[clique] = 0;
            _cliquesOf[u].Add(v);
        }
    }

    private void UpdateDegree(int u, int degree)
    {
        if (degree == _degrees[u]) return;

        _degrees[u] = degree;
        _byDegree[degree].Push(u);
        _lowest = Math.Min(_lowest, degree);
    }
}
