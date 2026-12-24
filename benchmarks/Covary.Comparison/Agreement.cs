using BenchmarkDotNet.Running;
using Covary.Comparison.Distributions;
using Covary.Comparison.Libraries;

namespace Covary.Comparison;

/// <summary>
/// Runs every benchmark and compares the answers of the libraries, so that none of them can win by being wrong.
/// </summary>
internal static class Agreement
{
    // as a share of the largest number in the answer. Rounding stays well below it at the sizes used here, and a wrong
    // method is far above it
    private const double Tolerance = 1e-9;

    public static void Check(IEnumerable<Type> comparisons)
    {
        var sameWork = comparisons
            .SelectMany(type => BenchmarkConverter.TypeToBenchmarks(type).BenchmarksCases)
            .GroupBy(Report.RowName);

        foreach (var row in sameWork)
        {
            double[]? first = null;
            foreach (var benchmark in row)
            {
                var (library, answer) = Run(benchmark);
                if (benchmark.Descriptor.WorkloadMethod.Name == nameof(NormalComparison.Samples))
                {
                    CheckSamples(library, answer);
                    continue;
                }

                first ??= answer;
                CheckSame(row.Key, library, answer, first);
            }

            Console.WriteLine($"The answers agree: {row.Key}");
        }
    }

    private static (Library Library, double[] Answer) Run(BenchmarkCase benchmark)
    {
        var type = benchmark.Descriptor.Type;
        var comparison = (Comparison)Activator.CreateInstance(type)!;
        foreach (var parameter in benchmark.Parameters.Items)
        {
            type.GetProperty(parameter.Name)!.SetValue(comparison, parameter.Value);
        }

        benchmark.Descriptor.GlobalSetupMethod!.Invoke(comparison, null);

        // run it twice, because the second answer is wrong if the first run changed the input
        benchmark.Descriptor.WorkloadMethod.Invoke(comparison, null);
        var answer = benchmark.Descriptor.WorkloadMethod.Invoke(comparison, null)!;

        return (comparison.Library, answer as double[] ?? comparison.Library.Read(answer));
    }

    private static void CheckSame(string name, Library library, double[] answer, double[] first)
    {
        if (answer.Length != first.Length)
            throw new InvalidOperationException(
                $"{name}: {library} gives {answer.Length} numbers, and {first.Length} were expected");

        var largest = first.Max(Math.Abs);
        for (var i = 0; i < first.Length; i++)
        {
            // written so that NaN fails too
            if (!(Math.Abs(answer[i] - first[i]) <= Tolerance * largest))
                throw new InvalidOperationException(
                    $"{name}: number {i} is {answer[i]} from {library}, and {first[i]} from Covary");
        }
    }

    /// <summary>Random numbers differ each time, so this checks their mean and variance.</summary>
    private static void CheckSamples(Library library, double[] samples)
    {
        // the mean of n samples has a standard deviation of 1 / root(n), and their variance one of root(2 / n)
        // six of those are passed by chance about twice in a billion runs
        var n = samples.Length;
        var mean = samples.Average();
        var variance = samples.Sum(x => (x - mean) * (x - mean)) / (n - 1);

        if (!(Math.Abs(mean) <= 6 / Math.Sqrt(n)) || !(Math.Abs(variance - 1) <= 6 * Math.Sqrt(2.0 / n)))
            throw new InvalidOperationException(
                $"The samples of {library} have a mean of {mean} and a variance of {variance}, not 0 and 1");
    }
}
