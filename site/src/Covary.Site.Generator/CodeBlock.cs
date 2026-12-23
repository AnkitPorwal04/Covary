using System.Text.RegularExpressions;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Covary.Site.Generator;

/// <summary>One csharp block of a Markdown file.</summary>
internal sealed class CodeBlock
{
    // the end has at least as many backticks as the start, so a longer fence can show how to write a csharp block
    private static readonly Regex Fence = new(
        @"^(?<fence>`{3,}) *(?<language>[^\s`]*)[^\n`]*\n(?<code>.*?)^\k<fence>`*\s*?$",
        RegexOptions.Multiline | RegexOptions.Singleline);

    private readonly string _code;
    private readonly CompilationUnitSyntax _syntax;

    /// <summary>The line of the Markdown where the code starts, counted from 1.</summary>
    public int Line { get; }

    /// <summary>The using lines at the top, which C# only accepts outside the class.</summary>
    public string Usings => _code.Substring(0, _syntax.Usings.FullSpan.End);

    public string Statements => _code.Substring(_syntax.Usings.FullSpan.End);

    public int StatementsLine => Line + LinesIn(Usings);

    public IEnumerable<Diagnostic> SyntaxErrors =>
        _syntax.GetDiagnostics().Where(problem => problem.Severity == DiagnosticSeverity.Error);

    private CodeBlock(string code, int line)
    {
        _code = code;
        _syntax = SyntaxFactory.ParseCompilationUnit(code);
        Line = line;
    }

    public static IReadOnlyList<CodeBlock> FindAll(string markdown) =>
    [
        .. Fence.Matches(markdown)
            .Cast<Match>()
            .Where(match => match.Groups["language"].Value == "csharp")
            .Select(match => match.Groups["code"])
            .Select(code => new CodeBlock(code.Value, LinesIn(markdown.Substring(0, code.Index)) + 1)),
    ];

    private static int LinesIn(string text) => text.Count(letter => letter == '\n');
}
