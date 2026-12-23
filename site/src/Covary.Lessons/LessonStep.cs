namespace Covary.Lessons;

/// <summary>One csharp block of a lesson, and what it showed.</summary>
public sealed class LessonStep(int line)
{
    /// <summary>The line of the Markdown where the code starts, counted from 1.</summary>
    public int Line { get; } = line;

    /// <summary>The results as HTML. Empty if the block showed nothing.</summary>
    public string Html { get; internal set; } = "";

    public IReadOnlyList<SliderRange> Sliders { get; internal set; } = [];
}

/// <summary>A slider, before the reader moves it.</summary>
public sealed record SliderRange(string Label, double From, double To, double Step, double Start);
