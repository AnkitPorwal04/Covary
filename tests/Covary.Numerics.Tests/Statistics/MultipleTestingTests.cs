using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.Distributions.SamplingAssertions;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class MultipleTestingTests
{
    [Fact]
    public void Holm_WhenGivenWorkedExample_ReturnsExpectedValuesInOrder()
    {
        // in order they are 0.001 * 4, 0.1 * 3, 0.5 * 2 and 0.6 * 1, but the last cannot be below the one before it
        AssertClose([1, 1, 0.3, 0.004], MultipleTesting.Holm([0.5, 0.6, 0.1, 0.001]), 5e-9);
    }

    [Fact]
    public void Holm_WhenAnEarlierPValueIsLarger_NeverGoesDown()
    {
        // 0.02 * 2 = 0.04 is above 0.03 * 1
        AssertClose([0.03, 0.04, 0.04], MultipleTesting.Holm([0.01, 0.02, 0.03]), 5e-9);
    }

    [Fact]
    public void Holm_WhenAPValueWouldPassOne_StopsThere()
    {
        Assert.Equal([1, 1], MultipleTesting.Holm([0.6, 0.7]));
    }

    [Fact]
    public void BenjaminiHochberg_WhenGivenSciPysExamples_AgreesWithSciPy()
    {
        // from the documentation of scipy.stats.false_discovery_control. The second is from the paper of 1995
        AssertClose([0.6, 0.6, 0.2, 0.004], MultipleTesting.BenjaminiHochberg([0.5, 0.6, 0.1, 0.001]), 5e-9);
        AssertClose(
            [0.0015, 0.003, 0.0095, 0.035625, 0.0603, 0.06385714, 0.06385714, 0.0645, 0.0765, 0.486, 0.58118182,
                0.714875, 0.75323077, 0.81321429, 1],
            MultipleTesting.BenjaminiHochberg(
                [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240, 0.4262, 0.5719,
                    0.6528, 0.7590, 1.000]),
            5e-9);
    }

    [Fact]
    public void Adjustments_WhenHalfOfTheTestsFindSomething_KeepTheirPromises()
    {
        // 10 true null hypotheses, whose p-values are uniform, and 10 real differences with small ones
        const int Repeats = 5_000;
        var random = new Random(1);

        var repeatsWithFalseAlarm = 0;
        var falseShares = new double[Repeats];
        for (var repeat = 0; repeat < Repeats; repeat++)
        {
            double[] pValues = [.. Enumerable.Range(0, 20).Select(
                i => i < 10 ? random.NextDouble() : 0.01 * random.NextDouble())];

            if (MultipleTesting.Holm(pValues)[..10].Any(pValue => pValue <= 0.05)) repeatsWithFalseAlarm++;

            var adjusted = MultipleTesting.BenjaminiHochberg(pValues);
            var falseAlarms = adjusted[..10].Count(pValue => pValue <= 0.05);
            falseShares[repeat] = falseAlarms / Math.Max(1.0, adjusted.Count(pValue => pValue <= 0.05));
        }

        Assert.InRange(repeatsWithFalseAlarm / (double)Repeats, 0.01, 0.05);

        // for independent tests it is exactly 5% of the share of null hypotheses that are true, here a half
        AssertMean(0.05 / 2, falseShares.Mean(), falseShares.SampleVariance(), Repeats);
    }

    [Fact]
    public void Adjustments_WhenThereIsOneTest_ChangeNothing()
    {
        Assert.Equal([0.03], MultipleTesting.Holm([0.03]));
        Assert.Equal([0.03], MultipleTesting.BenjaminiHochberg([0.03]));
    }

    [Fact]
    public void Adjustments_WhenAPValueIsWrong_ThrowNamingIt()
    {
        Assert.Throws<ArgumentException>("pValues", () => MultipleTesting.Holm([]));
        Assert.Throws<ArgumentOutOfRangeException>("pValues[1]", () => MultipleTesting.Holm([0.1, 1.2]));
        Assert.Throws<ArgumentOutOfRangeException>(
            "pValues[0]", () => MultipleTesting.BenjaminiHochberg([double.NaN]));
    }
}
