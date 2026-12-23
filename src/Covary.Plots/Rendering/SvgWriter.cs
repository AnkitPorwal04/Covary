using System.Globalization;
using System.Text;
using System.Xml;
using Covary.Plots.Layout;

namespace Covary.Plots.Rendering;

/// <summary>Writes the elements of an SVG document as text.</summary>
internal sealed class SvgWriter
{
    private const string SvgNamespace = "http://www.w3.org/2000/svg";

    private readonly XmlWriter _xml;

    private SvgWriter(XmlWriter xml) => _xml = xml;

    public static string Write(Action<SvgWriter> draw)
    {
        // the default line ending depends on the operating system, and a plot should give the same text on all of them
        var settings = new XmlWriterSettings { OmitXmlDeclaration = true, Indent = true, NewLineChars = "\n" };
        var svg = new StringBuilder();

        // the writer escapes text, so a label such as "a < b" cannot break the document
        using (var xml = XmlWriter.Create(svg, settings))
        {
            draw(new SvgWriter(xml));
        }

        return svg.ToString();
    }

    public void StartElement(string name, params ReadOnlySpan<(string Name, string Value)> attributes)
    {
        _xml.WriteStartElement(name, SvgNamespace);
        foreach (var (attribute, value) in attributes) _xml.WriteAttributeString(attribute, value);
    }

    /// <summary>Starts an svg element with its own coordinates, in pixels from its top left corner.</summary>
    public void StartDocument(
        double width,
        double height,
        params ReadOnlySpan<(string Name, string Value)> place) =>
        StartElement(
            "svg",
            [
                .. place,
                ("viewBox", $"0 0 {Number(width)} {Number(height)}"),
                ("width", Number(width)),
                ("height", Number(height)),
                ("font-family", "system-ui, sans-serif"),
            ]);

    public void EndElement() => _xml.WriteEndElement();

    public void WriteElement(string name, params ReadOnlySpan<(string Name, string Value)> attributes)
    {
        StartElement(name, attributes);
        EndElement();
    }

    /// <summary>A title element is not drawn, but a screen reader reads it out.</summary>
    public void WriteTitle(string title) =>
        _xml.WriteElementString("title", SvgNamespace, ReplaceInvalidCharacters(title));

    /// <summary>The anchor says which part of the text sits at x: its start, middle or end.</summary>
    public void DrawText(
        string text,
        double x,
        double y,
        string anchor,
        double fontSize = PlotLayout.FontSize,
        string? transform = null,
        PlotColor? color = null)
    {
        StartElement(
            "text",
            ("x", Number(x)),
            ("y", Number(y)),
            ("text-anchor", anchor),
            ("font-size", Number(fontSize)),
            ("fill", (color ?? PlotColor.Ink).ToString()));
        if (transform is not null) _xml.WriteAttributeString("transform", transform);
        _xml.WriteString(ReplaceInvalidCharacters(text));
        EndElement();
    }

    /// <summary>XML cannot hold some characters, such as control codes. U+FFFD is the usual stand-in for one.</summary>
    private static string ReplaceInvalidCharacters(string text)
    {
        // reading the text as runes already swaps half of a surrogate pair for U+FFFD
        // everything beyond the first 65536 characters (the BMP) is valid
        return string.Concat(text.EnumerateRunes().Select(
            rune => rune.IsBmp && !XmlConvert.IsXmlChar((char)rune.Value) ? Rune.ReplacementChar : rune));
    }

    /// <summary>Rounds to a hundredth of a pixel. A screen cannot show more, and the file stays small.</summary>
    public static string Number(double value) => value.ToString("0.##", CultureInfo.InvariantCulture);
}
