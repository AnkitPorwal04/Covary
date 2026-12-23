using System.Runtime.InteropServices.JavaScript;
using System.Runtime.Versioning;
using Covary.Lessons;

namespace Covary.Site.Browser;

/// <summary>Runs in the browser of a reader who moves a slider. The script sliders.js calls it.</summary>
[SupportedOSPlatform("browser")]
public static partial class Program
{
    public static void Main()
    {
        // only Run has work to do, and .NET wants a Main
    }

    /// <summary>The HTML of each step of a lesson.</summary>
    /// <param name="lesson">Its file, such as Learn/Probability/BinomialDistribution.md.</param>
    /// <param name="chosen">The value of each slider.</param>
    [JSExport]
    internal static string[] Run(string lesson, double[] chosen)
    {
        var code = Content.Create(lesson);
        code.Run(chosen);

        return [.. code.Steps.Select(step => step.Html)];
    }
}
