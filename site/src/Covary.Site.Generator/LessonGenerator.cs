using System.Collections.Immutable;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;

namespace Covary.Site.Generator;

/// <summary>Turns the csharp blocks of each Markdown file into one class, which the compiler checks as usual.</summary>
[Generator]
public sealed class LessonGenerator : IIncrementalGenerator
{
    public void Initialize(IncrementalGeneratorInitializationContext context)
    {
        var files = context.AdditionalTextsProvider.Where(file => file.Path.EndsWith(".md"));

        var names = files.Select((file, _) => NameOf(file)).Where(IsValid);

        context.RegisterSourceOutput(files, WriteLesson);
        context.RegisterSourceOutput(names.Collect(), WriteContent);
    }

    /// <summary>The path inside the content folder, such as Learn/Probability/BinomialDistribution.md.</summary>
    private static string NameOf(AdditionalText file) =>
        Regex.Replace(file.Path.Replace('\\', '/'), "^.*/content/", "");

    /// <summary>A name becomes a class, an address and part of links. Letters and digits are safe in all.</summary>
    private static bool IsValid(string name) => Regex.IsMatch(name, @"^([A-Za-z0-9]+/)*[A-Za-z0-9]+\.md$");

    private static string ClassNameOf(string name) => "Lesson_" + Regex.Replace(name, @"\W", "_");

    private static void WriteLesson(SourceProductionContext context, AdditionalText file)
    {
        var name = NameOf(file);
        if (!IsValid(name))
        {
            context.ReportDiagnostic(Diagnostic.Create(
                "LESSON1",
                "Lessons",
                "use only letters and digits in file and folder names, as in FairBets.md",
                DiagnosticSeverity.Error,
                DiagnosticSeverity.Error,
                isEnabledByDefault: true,
                warningLevel: 0,
                location: Location.Create(file.Path, default, default)));
            return;
        }

        var blocks = CodeBlock.FindAll(file.GetText(context.CancellationToken)!.ToString());
        var errors = blocks
            .SelectMany(block => block.SyntaxErrors.Select(error => MoveToMarkdown(error, block, file.Path)))
            .ToList();

        foreach (var error in errors)
        {
            context.ReportDiagnostic(error);
        }

        // a missing brace would confuse the compiler about everything after it, so it only sees files without one
        var className = ClassNameOf(name);
        context.AddSource(className, WriteClass(className, file.Path, errors.Count == 0 ? blocks : []));
    }

    private static Diagnostic MoveToMarkdown(Diagnostic error, CodeBlock block, string path)
    {
        var span = error.Location.GetLineSpan().Span;
        var start = new LinePosition(span.Start.Line + block.Line - 1, span.Start.Character);
        var end = new LinePosition(span.End.Line + block.Line - 1, span.End.Character);

        return Diagnostic.Create(
            error.Id,
            error.Descriptor.Category,
            error.GetMessage(),
            error.Severity,
            error.DefaultSeverity,
            isEnabledByDefault: true,
            error.WarningLevel,
            location: Location.Create(path, error.Location.SourceSpan, new LinePositionSpan(start, end)));
    }

    private static string WriteClass(string className, string path, IReadOnlyList<CodeBlock> blocks)
    {
        var usings = new StringBuilder();
        var steps = new StringBuilder();

        foreach (var block in blocks)
        {
            usings.Append(LineDirective(block.Line, path)).Append(block.Usings);

            steps.AppendLine($"NextStep(line: {block.Line});");
            steps.Append(LineDirective(block.StatementsLine, path)).Append(block.Statements);
            steps.AppendLine("#line default");
        }

        return $$"""
            #nullable enable
            {{usings}}
            #line default
            namespace Covary.Lessons;

            internal sealed class {{className}} : Lesson
            {
                public override void Run()
                {
            {{steps}}
                }
            }
            """;
    }

    /// <summary>Makes the compiler report a mistake at its line in the Markdown.</summary>
    private static string LineDirective(int line, string path) => $"#line {line} \"{path}\"\n";

    private static void WriteContent(SourceProductionContext context, ImmutableArray<string> names)
    {
        var cases = names.Select(name => $"        \"{name}\" => new {ClassNameOf(name)}(),");

        context.AddSource("Content", $$"""
            namespace Covary.Lessons;

            /// <summary>Every Markdown file in the content folder, by its path there.</summary>
            public static class Content
            {
                public static Lesson Create(string name) => name switch
                {
            {{string.Join("\n", cases)}}
                    _ => throw new System.ArgumentException($"There is no lesson called {name}", nameof(name)),
                };
            }
            """);
    }
}
