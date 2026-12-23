// Runs each C# block of the READMEs as a program. From the top folder: dotnet run examples/RunReadmes.cs
// Each Console.WriteLine is on one line and prints one line, which is the comment beside it. Without a comment, the
// README must have that line between backticks.

using System.Diagnostics;
using System.Text.RegularExpressions;

const string Folder = "out/readmes";
var blocks = new List<(string Name, string Place, string Readme, string Code)>();
foreach (var path in Directory.GetFiles("src", "README.md", SearchOption.AllDirectories).Prepend("README.md"))
{
    var readme = File.ReadAllText(path).ReplaceLineEndings("\n");
    var matches = Regex.Matches(readme, "(?ms)(?<=^```csharp\n).*?(?=^```$)");

    // a block that is written in another way, such as ~~~cs, would be left out without a word
    if (matches.Count != Regex.Count(readme, @"(?i)(```|~~~)[ \t]*(csharp|cs\b|c#)"))
        throw new FormatException($"{path} has a C# block that does not begin with ```csharp and end with ```");

    foreach (Match block in matches)
    {
        var name = $"Block{blocks.Count}";
        var line = readme[..block.Index].Count(character => character == '\n') + 1;
        blocks.Add((name, $"{path}:{line}", readme, block.Value));

        // with #line, the compiler and a stack trace name the README and its line
        Directory.CreateDirectory($"{Folder}/{name}");
        File.WriteAllText($"{Folder}/{name}/{name}.cs", $"#line {line} \"{Path.GetFullPath(path)}\"\n{block.Value}");
        File.WriteAllText($"{Folder}/{name}/{name}.csproj",
            "<Project Sdk='Microsoft.NET.Sdk'><PropertyGroup><OutputType>Exe</OutputType>" +
            "<InvariantGlobalization>true</InvariantGlobalization></PropertyGroup>" +
            "<ItemGroup><ProjectReference Include='../../../src/*/*.csproj' /></ItemGroup></Project>");
    }
}

// one solution builds them side by side
var projects = blocks.Select(block => $"<Project Path='{block.Name}/{block.Name}.csproj' />");
File.WriteAllText($"{Folder}/Readmes.slnx", $"<Solution>{string.Concat(projects)}</Solution>");
var (failed, output) = Run(Folder, "build", "-c", "Release", "-v", "quiet", "--nologo");
if (failed)
{
    Console.WriteLine(output);
    return 1;
}

foreach (var (name, place, readme, code) in blocks)
{
    (var threw, output) = Run($"{Folder}/{name}", $"bin/Release/net10.0/{name}.dll");
    var printed = output.Split('\n', StringSplitOptions.RemoveEmptyEntries);
    var comments = Regex.Matches(code, @"Console\.WriteLine\(.*\);(?: *// (.*))?").Select(call => call.Groups[1].Value);
    var agrees = printed.Length == comments.Count() && printed.Zip(comments).All(pair =>
        pair.Second == "" ? readme.Contains($"`{pair.First}`") : pair.Second == pair.First);
    if (agrees && !threw) continue;
    Console.WriteLine($"{place} {(threw ? "throws" : "does not print what its comments say")}. It prints:\n{output}");
    failed = true;
}

Console.WriteLine($"Tried {blocks.Count} blocks");
return failed || blocks.Count == 0 ? 1 : 0;

static (bool Failed, string Output) Run(string folder, params string[] arguments)
{
    var start = new ProcessStartInfo("dotnet", arguments) { WorkingDirectory = folder, RedirectStandardOutput = true };
    using var process = Process.Start(start)!;
    var output = process.StandardOutput.ReadToEnd().ReplaceLineEndings("\n");
    process.WaitForExit();
    return (process.ExitCode != 0, output);
}
