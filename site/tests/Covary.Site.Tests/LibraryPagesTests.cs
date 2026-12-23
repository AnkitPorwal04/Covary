using System.Text.RegularExpressions;

namespace Covary.Site.Tests;

public class LibraryPagesTests
{
    private static readonly SiteResult Site = BuildLibrary("""
        namespace Covary.Shapes
        {
            /// <summary>No answer.</summary>
            public class Problem { private Problem() { } }
        }
        namespace Covary.Shapes.LinearAlgebra
        {
            /// <summary>A grid of numbers, e.g. a table. It is never empty.</summary>
            public class Grid<T>
            {
                private Grid() { }
                public int Rows => 1;
                public T this[int row, int column] => default!;
            }
            public class Row { }
        }
        """);

    [Fact]
    public void Build_WhenAPackageHasAreas_ListsTheirTypes()
    {
        var home = TestSite.ReadPage(Site, "/library/");
        Assert.Contains("1 packages and 3 types", home);
        Assert.Contains("<p>For shapes.</p>", home);
        Assert.Contains("<h2>A first program</h2><pre><code>", home);
        Assert.Contains("""<li><a href="/library/" aria-current="page">Library</a></li>""", home);
        Assert.Contains("""<ul><li><ul><li><a href="/library/shapes/problem/">""", home);
        Assert.Contains(
            """<li><a href="/library/shapes/linear-algebra/">Linear algebra</a><ul><li><a href="/library/sha""",
            home);

        var package = TestSite.ReadPage(Site, "/library/shapes/");
        Assert.Contains("<pre><code>dotnet add reference ../Covary/src/Covary.Shapes</code></pre>", package);
        Assert.Contains("<code>dotnet add package Covary.Shapes</code>", package);
        Assert.Contains("<h2>A first program</h2><pre><code>", package);
        Assert.Contains("<h2>Types</h2>", package);
        Assert.Matches("Linear algebra</a></h2>.*<dt><a href=\"/library/shapes/linear-algebra/grid/\">", package);

        var area = TestSite.ReadPage(Site, "/library/shapes/linear-algebra/");
        Assert.Contains("using Covary.Shapes.LinearAlgebra;", area);
        Assert.Contains("<dd>A grid of numbers, e.g. a table. It is never empty.</dd>", area);
    }

    [Theory]
    [InlineData("/library/shapes/", "Library")]
    [InlineData("/library/shapes/problem/", "Library / Covary.Shapes")]
    [InlineData("/library/shapes/linear-algebra/", "Library / Covary.Shapes")]
    [InlineData("/library/shapes/linear-algebra/grid/", "Library / Covary.Shapes / Linear algebra")]
    public void Build_WhenAPageIsInTheLibrary_LeadsBackUp(string address, string path)
    {
        var page = TestSite.ReadPage(Site, address);
        var breadcrumb = Regex.Match(page, """<nav aria-label="Breadcrumb">(.*?)</nav>""").Groups[1].Value;

        Assert.Equal(path, Regex.Replace(breadcrumb, "<.*?>", "").Replace("/", " / "));
    }

    [Fact]
    public void Build_WhenAPageIsInTheLibrary_ListsWhatIsBesideIt()
    {
        var type = TestSite.ReadPage(Site, "/library/shapes/linear-algebra/grid/");
        Assert.Contains("""<nav aria-label="Linear algebra"><ul><li><a href="/library/shapes/linear-a""", type);
        Assert.Contains(
            """grid/" aria-current="page"><code>Grid&lt;T&gt;</code></a>""",
            type);
        Assert.DoesNotContain("/library/shapes/problem/", type);

        var package = TestSite.ReadPage(Site, "/library/shapes/");
        Assert.Contains("""<li><a href="/library/shapes/" aria-current="page">Covary.Shapes</a></li>""", package);
        Assert.Contains("""<a href="/library/shapes/linear-algebra/">Linear algebra</a></li></ul></nav>""", package);
    }

    [Fact]
    public void Build_WhenATypeHasAPage_ShowsItsNamespaceAndMembers()
    {
        var grid = TestSite.ReadPage(Site, "/library/shapes/linear-algebra/grid/");
        Assert.Contains("<code>using Covary.Shapes.LinearAlgebra;</code>", grid);
        Assert.Matches("<dt id=\"Rows\"><p><code>(<[^>]*>)*int(<[^>]*>)* ?</code></p><p><code>(<[^>]*>)*Rows<", grid);

        // ReadPage leaves out spaces beside a tag, and these must stay
        var text = Regex.Replace(Site.Pages["/library/shapes/linear-algebra/grid/"], "<[^>]*>", "");
        Assert.Contains("this[int row, int column]", text);

        Assert.Contains("<code>using Covary.Shapes;</code>", TestSite.ReadPage(Site, "/library/shapes/problem/"));
    }

    [Theory]
    [InlineData(3, false)]
    [InlineData(4, true)]
    public void Build_WhenATypeHasManyMembers_StartsWithTheirNames(int count, bool hasList)
    {
        var members = Enumerable.Range(1, count).Select(i => $"public void M{i}() {{ }} public void M{i}(int a) {{ }}");
        var site = BuildLibrary($"namespace Covary.Shapes; public class Big {{ {string.Concat(members)} }}");

        var page = TestSite.ReadPage(site, "/library/shapes/big/");
        Assert.Equal(hasList, page.Contains("""<h2>Members</h2><ul><li><a href="#M1"><code>M1</code></a></li><li>"""));
    }

    private static SiteResult BuildLibrary(string code) => TestSite.Build(
        [("Index.md", "# Learn maths")],
        withDrafts: false,
        LibraryReader.Read([("Covary.Shapes/Code.cs", code)]));
}
