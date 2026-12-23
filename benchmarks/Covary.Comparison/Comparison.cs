using BenchmarkDotNet.Attributes;
using Covary.Comparison.Libraries;

namespace Covary.Comparison;

/// <summary>What the benchmarks share: each one runs for every library.</summary>
public abstract class Comparison
{
    public static IEnumerable<Library> Libraries => Library.All();

    [ParamsSource(nameof(Libraries))]
    public Library Library { get; set; } = null!;
}
