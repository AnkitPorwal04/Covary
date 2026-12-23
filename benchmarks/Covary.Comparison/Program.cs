using BenchmarkDotNet.Running;
using Covary.Comparison;

// no arguments: check the answers, time everything, and write the table
// check: only check the answers
// anything else goes to BenchmarkDotNet, such as --filter '*Fourier*' --job Dry
// only one job at a time, because the table has one time for each library and size
if (args is [] or ["check"])
{
    Agreement.Check(typeof(Comparison).Assembly.GetTypes().Where(type => type.BaseType == typeof(Comparison)));
}

if (args is ["check"]) return;

// 10 runs of about a quarter of a second each, where BenchmarkDotNet would do up to 100 of half a second
string[] everything =
    ["--filter", "*", "--warmupCount", "3", "--iterationCount", "10", "--iterationTime", "250"];
var summaries = BenchmarkSwitcher.FromAssembly(typeof(Comparison).Assembly)
    .Run(args is [] ? everything : args)
    .ToList();
if (summaries.All(summary => summary.Reports.IsEmpty)) return;

var path = Path.Combine(summaries[0].ResultsDirectoryPath, $"comparison-{DateTime.Now:yyyy-MM-dd-HHmm}.md");
File.WriteAllText(path, Report.Write(summaries));
Console.WriteLine($"The table is in {path}");
