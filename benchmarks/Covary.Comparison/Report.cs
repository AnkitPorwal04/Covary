using System.Globalization;
using System.Reflection;
using System.Text;
using BenchmarkDotNet.Parameters;
using BenchmarkDotNet.Reports;
using BenchmarkDotNet.Running;

namespace Covary.Comparison;

/// <summary>Writes the mean times as one table in Markdown, with a row for each piece of work.</summary>
internal static class Report
{
    /// <summary>What is worked out and how large it is, without the library: "Cholesky, 512 rows".</summary>
    public static string RowName(BenchmarkCase benchmark)
    {
        var work = benchmark.Descriptor.WorkloadMethodDisplayInfo.Trim('\'');
        var size = Size(benchmark);

        return string.Create(CultureInfo.InvariantCulture, $"{work}, {size.Value:N0} {size.Name.ToLowerInvariant()}");
    }

    /// <summary>The parameter beside the library. Its name is what it counts, such as Rows.</summary>
    public static ParameterInstance Size(BenchmarkCase benchmark) =>
        benchmark.Parameters.Items.Single(parameter => parameter.Name != nameof(Comparison.Library));

    public static string LibraryName(BenchmarkCase benchmark) => $"{benchmark.Parameters[nameof(Comparison.Library)]}";

    public static string Write(IReadOnlyList<Summary> summaries)
    {
        var reports = summaries.SelectMany(summary => summary.Reports).ToList();
        var libraries = reports.Select(report => LibraryName(report.BenchmarkCase)).Distinct().ToList();

        var text = new StringBuilder();
        text.AppendLine("# Covary beside Math.NET and Tuna").AppendLine();
        text.AppendLine(CultureInfo.InvariantCulture, $"Measured on {DateTime.Now:d MMMM yyyy}.").AppendLine();
        text.AppendLine("```text");
        text.AppendJoin(Environment.NewLine, summaries[0].HostEnvironmentInfo.ToFormattedString()).AppendLine();
        text.AppendLine($"Runtime: {reports[0].GetRuntimeInfo()}");
        text.AppendLine(CultureInfo.InvariantCulture, $"Job: {reports[0].BenchmarkCase.Job.DisplayInfo}");
        text.AppendLine($"Covary {Version("Covary.Numerics")}");
        text.AppendLine($"Math.NET Numerics {Version("MathNet.Numerics")}");
        text.AppendLine($"Tuna {Version("Tuna")}");
        text.AppendLine("```").AppendLine();
        text.AppendLine(
            "Each time is the mean for one call. The shortest in a row is bold, but a few percent is only noise. " +
            "Covary uses one thread. benchmarks/README.md lists the differences that are left.");
        if (!libraries.Any(library => library.Contains("MKL")))
            text.AppendLine("Math.NET runs its own C# code here. With MKL, a native library, it can be much faster.");
        text.AppendLine();

        text.AppendLine($"| Work and size | {string.Join(" | ", libraries)} |");
        text.AppendLine($"| --- |{string.Concat(libraries.Select(_ => " ---: |"))}");
        foreach (var row in reports.GroupBy(report => RowName(report.BenchmarkCase)))
        {
            var means = row.ToDictionary(
                report => LibraryName(report.BenchmarkCase), report => report.ResultStatistics?.Mean);
            var shortest = means.Values.Min();
            var cells = libraries.Select(library => Cell(means.GetValueOrDefault(library), shortest));
            text.AppendLine($"| {row.Key} | {string.Join(" | ", cells)} |");
        }

        return text.ToString();
    }

    /// <summary>A mean in the unit that suits it, or "failed" if the benchmark gave none.</summary>
    private static string Cell(double? nanoseconds, double? shortest)
    {
        if (nanoseconds is not { } time) return "failed";

        var (value, unit) = time switch
        {
            < 1e3 => (time, "ns"),
            < 1e6 => (time / 1e3, "us"),
            < 1e9 => (time / 1e6, "ms"),
            _ => (time / 1e9, "s"),
        };
        var format = value < 10 ? "F2" : value < 100 ? "F1" : "F0"; // three digits, as the rest is noise
        var cell = $"{value.ToString(format, CultureInfo.InvariantCulture)} {unit}";

        return time == shortest ? $"**{cell}**" : cell;
    }

    /// <summary>The version in the assembly. For Covary it ends with the commit.</summary>
    private static string Version(string assembly) =>
        Assembly.Load(assembly).GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion;
}
