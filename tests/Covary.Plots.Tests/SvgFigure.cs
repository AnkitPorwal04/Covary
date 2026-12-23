using System.Globalization;
using System.Text.RegularExpressions;
using System.Xml.Linq;

namespace Covary.Plots.Tests;

/// <summary>Reads a drawn figure back, so tests can ask what is in it.</summary>
internal sealed class SvgFigure(string svg)
{
    private readonly XElement _root = XElement.Parse(svg);

    public double Width => (double)_root.Attribute("width")!;

    public double Height => (double)_root.Attribute("height")!;

    /// <summary>The edges of the area that holds the data, in pixels.</summary>
    public (double Left, double Top, double Right, double Bottom) Frame
    {
        get
        {
            double[] box = [.. ((string)Shapes("svg").Single().Attribute("viewBox")!).Split(' ').Select(Parse)];

            return (box[0], box[1], box[0] + box[2], box[1] + box[3]);
        }
    }

    /// <summary>The coordinates of each data line, in drawing order.</summary>
    public double[][] Lines =>
    [
        .. Shapes("path")
            .Where(p => p.Attribute("stroke-width") is not null)
            .Select(PathNumbers)
    ];

    /// <summary>The coordinates around the outline of each band, in drawing order.</summary>
    public double[][] Bands =>
    [
        .. Shapes("path")
            .Where(p => p.Attribute("opacity") is not null)
            .Select(PathNumbers)
    ];

    /// <summary>
    /// Each bar as its left, zero, end, right and zero again, in drawing order.
    /// One path holds all the bars of a series.
    /// </summary>
    public double[][] Bars =>
    [
        .. Shapes("path")
            .Where(p => p.Attribute("fill-opacity") is not null)
            .SelectMany(p => PathNumbers(p).Chunk(5))
    ];

    /// <summary>The numbers in each grid line, in drawing order.</summary>
    public double[][] GridLines =>
    [
        .. Shapes("path")
            .Where(p => (string?)p.Attribute("stroke") == "#e5e5e5")
            .Select(PathNumbers)
    ];

    public IEnumerable<XElement> Shapes(string name) => _root.Descendants().Where(e => e.Name.LocalName == name);

    public XElement Text(string content) => Shapes("text").Single(t => t.Value == content);

    /// <summary>The x or y of each piece of text with this anchor, in drawing order.</summary>
    public double[] TextPositions(string anchor, string axis = "x") =>
    [
        .. Shapes("text")
            .Where(t => (string?)t.Attribute("text-anchor") == anchor)
            .Select(t => (double)t.Attribute(axis)!)
    ];

    public static double[] PathNumbers(XElement path) =>
        [.. Regex.Matches((string)path.Attribute("d")!, @"-?[\d.]+").Select(m => Parse(m.Value))];

    private static double Parse(string number) => double.Parse(number, CultureInfo.InvariantCulture);
}
