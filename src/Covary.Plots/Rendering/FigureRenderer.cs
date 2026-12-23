using Covary.Plots.Layout;
using static Covary.Plots.Rendering.SvgWriter;

namespace Covary.Plots.Rendering;

/// <summary>Draws the plots of a figure, each as an svg element inside the one of the figure.</summary>
internal static class FigureRenderer
{
    private const double TitleSize = 20;

    public static string Render(Figure figure, int width, int height)
    {
        var plots = FigureGrid.Place(figure, width, height);

        return Write(svg =>
        {
            svg.StartDocument(width, height);
            svg.WriteElement("rect", ("width", "100%"), ("height", "100%"), ("fill", "#fff"));

            if (figure.Title is { } title)
                svg.DrawText(title, width / 2.0, 28, "middle", PlotLayout.FitTitle(title, width, TitleSize));

            foreach (var (plot, layout, left, top) in plots)
            {
                PlotRenderer.Draw(svg, plot, layout, ("x", Number(left)), ("y", Number(top)));
            }

            svg.EndElement();
        });
    }
}
