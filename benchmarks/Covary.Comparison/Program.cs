using BenchmarkDotNet.Running;
using Covary.Comparison;
using Covary.Comparison.LinearAlgebra;

// no arguments: check the answers, time everything, and write the table
// check: only check the answers
// check quick: the same, without the matrices above 128 rows
// anything else goes to BenchmarkDotNet, such as --filter '*Fourier*' --job Dry, and checks what it timed
var all = typeof(Comparison).Assembly.GetTypes()
    .Where(type => type.BaseType == typeof(Comparison))
    .SelectMany(type => BenchmarkConverter.TypeToBenchmarks(type).BenchmarksCases);
if (args is ["check", "quick"])
{
    Agreement.Check(all.Where(
        benchmark => Report.Size(benchmark) is not { Name: nameof(MatrixComparison.Rows), Value: > 128 }));
    return;
}

if (args is [] or ["check"]) Agreement.Check(all);
if (args is ["check"]) return;

// 10 runs of about a quarter of a second each, where BenchmarkDotNet would do up to 100 of half a second
string[] everything =
    ["--filter", "*", "--warmupCount", "3", "--iterationCount", "10", "--iterationTime", "250"];
var summaries = BenchmarkSwitcher.FromAssembly(typeof(Comparison).Assembly)
    .Run(args is [] ? everything : args)
    .ToList();
var reports = summaries.SelectMany(summary => summary.Reports).ToList();
if (reports.Count == 0) return;

var benchmarks = reports.Select(report => report.BenchmarkCase).ToList();
var failed = reports.Where(report => report.ResultStatistics is null).Select(report => report.BenchmarkCase).ToList();
if (args is not []) Agreement.Check(benchmarks.Except(failed));

// the table has one time for each library and size, so it cannot show two jobs
if (benchmarks.DistinctBy(benchmark => benchmark.Job.DisplayInfo).Count() == 1)
{
    var path = Path.Combine(summaries[0].ResultsDirectoryPath, $"comparison-{DateTime.Now:yyyy-MM-dd-HHmm}.md");
    File.WriteAllText(path, Report.Write(summaries));
    Console.WriteLine($"The table is in {path}");
}

foreach (var benchmark in failed)
{
    Console.WriteLine($"Failed: {Report.RowName(benchmark)}, {Report.LibraryName(benchmark)}");
}
