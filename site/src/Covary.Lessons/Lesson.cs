using System.Net;
using Covary.Plots;

namespace Covary.Lessons;

/// <summary>The csharp blocks of one Markdown file, as one program. They can call Show and Slider.</summary>
public abstract class Lesson
{
    // small enough that the text of a picture can still be read on a phone
    private const int PictureWidth = 400;

    private readonly List<LessonStep> _steps = [];
    private IReadOnlyList<double> _chosen = [];

    /// <summary>The blocks that have started. After an exception, the last one is the block that failed.</summary>
    public IReadOnlyList<LessonStep> Steps => _steps;

    /// <summary>Runs with every slider at its start.</summary>
    public abstract void Run();

    /// <param name="chosen">The value of each slider, in the order in which the code asks for them.</param>
    public void Run(IReadOnlyList<double> chosen)
    {
        _chosen = chosen;
        Run();
    }

    protected void NextStep(int line) => _steps.Add(new LessonStep(line));

    protected void Show(string text) => AddHtml($"<pre><samp>{WebUtility.HtmlEncode(text)}</samp></pre>");

    /// <summary>Draws the plot. It needs a title, because a screen reader reads it out.</summary>
    protected void Show(Plot plot)
    {
        if (string.IsNullOrWhiteSpace(plot.Title)) throw new ArgumentException("Give the plot a Title", nameof(plot));

        ShowPicture(plot.Title, plot.ToSvg(PictureWidth, height: 300));
    }

    /// <summary>Draws several plots together. The figure needs a title as well, for a screen reader.</summary>
    protected void Show(Figure figure)
    {
        if (string.IsNullOrWhiteSpace(figure.Title))
            throw new ArgumentException("Give the figure a Title", nameof(figure));

        // a screen reader does not look inside a picture, so its label has to name the plots as well
        var titles = figure.Rows.SelectMany(row => row).Select(plot => plot.Title).OfType<string>();

        ShowPicture(string.Join(". ", [figure.Title, .. titles]), figure.ToSvg(PictureWidth));
    }

    /// <summary>A value that the reader can change. The start is a whole number of steps after from.</summary>
    protected double Slider(string label, double from, double to, double step, double start)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(label);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(from, to);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(step);
        ArgumentOutOfRangeException.ThrowIfLessThan(start, from);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(start, to);

        // a browser moves a slider to its nearest step, which would change the figure before the reader touched it
        // 1.2 / 0.1 is 11.999999999999998 as a double, so leave room for rounding
        var steps = (start - from) / step;
        if (Math.Abs(steps - Math.Round(steps)) > 1e-9)
            throw new ArgumentException($"{start} is not a whole number of steps of {step} from {from}", nameof(start));

        var before = _steps.Sum(block => block.Sliders.Count);
        _steps[^1].Sliders = [.. _steps[^1].Sliders, new SliderRange(label, from, to, step, start)];

        return before < _chosen.Count ? _chosen[before] : start;
    }

    private void ShowPicture(string title, string svg) => AddHtml($"""
        <div class="plot" role="img" aria-label="{WebUtility.HtmlEncode(title)}">
        {svg}
        </div>
        """);

    private void AddHtml(string html) => _steps[^1].Html += html;
}
