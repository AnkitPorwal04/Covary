using System.Numerics;
using Covary.Numerics.Signals;
using Covary.Numerics.Statistics;

namespace Covary.Numerics.Tests.Statistics;

/// <summary>
/// The certified datasets of NIST, the US standards institute, for basic statistics and one-way analysis of variance.
/// It worked out the answers with 500 digits, or made the data so that they are exact:
/// https://www.itl.nist.gov/div898/strd/. The regressions are in LinearRegressionTests and NonlinearRegressionTests.
/// </summary>
public class CertifiedStatisticsTests
{
    // the numbers that a lottery drew, from 0 to 999
    private static readonly double[] Lottery =
    [
        162, 671, 933, 414, 788, 730, 817, 33, 536, 875, 670, 236, 473, 167, 877, 980, 316, 950, 456, 92, 517, 557,
        956, 954, 104, 178, 794, 278, 147, 773, 437, 435, 502, 610, 582, 780, 689, 562, 964, 791, 28, 97, 848, 281,
        858, 538, 660, 972, 671, 613, 867, 448, 738, 966, 139, 636, 847, 659, 754, 243, 122, 455, 195, 968, 793, 59,
        730, 361, 574, 522, 97, 762, 431, 158, 429, 414, 22, 629, 788, 999, 187, 215, 810, 782, 47, 34, 108, 986, 25,
        644, 829, 630, 315, 567, 919, 331, 207, 412, 242, 607, 668, 944, 749, 168, 864, 442, 533, 805, 372, 63, 458,
        777, 416, 340, 436, 140, 919, 350, 510, 572, 905, 900, 85, 389, 473, 758, 444, 169, 625, 692, 140, 897, 672,
        288, 312, 860, 724, 226, 884, 508, 976, 741, 476, 417, 831, 15, 318, 432, 241, 114, 799, 955, 833, 358, 935,
        146, 630, 830, 440, 642, 356, 373, 271, 715, 367, 393, 190, 669, 8, 861, 108, 795, 269, 590, 326, 866, 64, 523,
        862, 840, 219, 382, 998, 4, 628, 305, 747, 247, 34, 747, 729, 645, 856, 974, 24, 568, 24, 694, 608, 480, 410,
        729, 947, 293, 53, 930, 223, 203, 677, 227, 62, 455, 387, 318, 562, 242, 428, 968
    ];

    // the deflection of a steel and concrete beam
    private static readonly double[] Lew =
    [
        -213, -564, -35, -15, 141, 115, -420, -360, 203, -338, -431, 194, -220, -513, 154, -125, -559, 92, -21, -579,
        -52, 99, -543, -175, 162, -457, -346, 204, -300, -474, 164, -107, -572, -8, 83, -541, -224, 180, -420, -374,
        201, -236, -531, 83, 27, -564, -112, 131, -507, -254, 199, -311, -495, 143, -46, -579, -90, 136, -472, -338,
        202, -287, -477, 169, -124, -568, 17, 48, -568, -135, 162, -430, -422, 172, -74, -577, -13, 92, -534, -243,
        194, -355, -465, 156, -81, -578, -64, 139, -449, -384, 193, -198, -538, 110, -44, -577, -6, 66, -552, -164,
        161, -460, -344, 205, -281, -504, 134, -28, -576, -118, 156, -437, -381, 200, -220, -540, 83, 11, -568, -160,
        172, -414, -408, 188, -125, -572, -32, 139, -492, -321, 205, -262, -504, 142, -83, -574, 0, 48, -571, -106,
        137, -501, -266, 190, -391, -406, 194, -186, -553, 83, -13, -577, -49, 103, -515, -280, 201, 300, -506, 131,
        -45, -578, -80, 138, -462, -361, 201, -211, -554, 32, 74, -533, -235, 187, -372, -442, 182, -147, -566, 25, 68,
        -535, -244, 194, -351, -463, 174, -125, -570, 15, 72, -550, -190, 172, -424, -385, 198, -218, -536, 96
    ];

    // the transmittance of a filter
    private static readonly double[] Mavro =
    [
        2.00180, 2.00170, 2.00180, 2.00190, 2.00180, 2.00170, 2.00150, 2.00140, 2.00150, 2.00150, 2.00170, 2.00180,
        2.00180, 2.00190, 2.00190, 2.00210, 2.00200, 2.00160, 2.00140, 2.00130, 2.00130, 2.00150, 2.00150, 2.00160,
        2.00150, 2.00140, 2.00130, 2.00140, 2.00150, 2.00140, 2.00150, 2.00160, 2.00150, 2.00160, 2.00190, 2.00200,
        2.00200, 2.00210, 2.00220, 2.00230, 2.00240, 2.00250, 2.00270, 2.00260, 2.00260, 2.00260, 2.00270, 2.00260,
        2.00250, 2.00240
    ];

    // the speed of light in air, in millions of metres a second, as Michelson measured it in 1879
    private static readonly double[] Michelso =
    [
        299.85, 299.74, 299.90, 300.07, 299.93, 299.85, 299.95, 299.98, 299.98, 299.88, 300.00, 299.98, 299.93, 299.65,
        299.76, 299.81, 300.00, 300.00, 299.96, 299.96, 299.96, 299.94, 299.96, 299.94, 299.88, 299.80, 299.85, 299.88,
        299.90, 299.84, 299.83, 299.79, 299.81, 299.88, 299.88, 299.83, 299.80, 299.79, 299.76, 299.80, 299.88, 299.88,
        299.88, 299.86, 299.72, 299.72, 299.62, 299.86, 299.97, 299.95, 299.88, 299.91, 299.85, 299.87, 299.84, 299.84,
        299.85, 299.84, 299.84, 299.84, 299.89, 299.81, 299.81, 299.82, 299.80, 299.77, 299.76, 299.74, 299.75, 299.76,
        299.91, 299.92, 299.89, 299.86, 299.88, 299.72, 299.84, 299.85, 299.85, 299.78, 299.89, 299.84, 299.78, 299.81,
        299.76, 299.81, 299.79, 299.81, 299.82, 299.85, 299.87, 299.87, 299.81, 299.74, 299.81, 299.94, 299.95, 299.80,
        299.81, 299.87
    ];

    // the mean, the standard deviation, and the correlation of each value with the next
    // DisableDiscoveryEnumeration below saves half a minute, because xunit then does not list each case beforehand
    public static TheoryData<string, double[], double, double, double> Samples => new()
    {
        { "PiDigits", DigitsOfPi(), 4.5348, 2.86733906028871, -0.00355099287237972 },
        { "Lottery", Lottery, 518.95871559633, 291.699727470969, -0.120948622967393 },
        { "Lew", Lew, -177.435, 277.332168044316, -0.307304800605679 },
        { "Mavro", Mavro, 2.001856, 0.000429123454003053, 0.937989183438248 },
        { "Michelso", Michelso, 299.8524, 0.0790105478190518, 0.535199668621283 },
        { "NumAcc1", [10000001, 10000003, 10000002], 10000002, 1, -0.5 },
        { "NumAcc2", InTurns(1.2, 1.1, 1.3, 1001), 1.2, 0.1, -0.999 },
        { "NumAcc3", InTurns(1000000.2, 1000000.1, 1000000.3, 1001), 1000000.2, 0.1, -0.999 },
        { "NumAcc4", InTurns(10000000.2, 10000000.1, 10000000.3, 1001), 10000000.2, 0.1, -0.999 }
    };

    [Theory]
    [MemberData(nameof(Samples), DisableDiscoveryEnumeration = true)]
    public void Statistics_ForEachCertifiedSample_AgreeWithNist(
        string name, double[] values, double mean, double deviation, double autocorrelation)
    {
        var running = new RunningStatistics();
        foreach (var value in values)
        {
            running.Add(value);
        }

        var tolerance = Tolerance(mean, deviation);
        AssertSameDigits(name, mean, values.Mean(), 1e-15);
        AssertSameDigits(name, mean, running.Mean, 1e-15);
        AssertSameDigits(name, deviation, values.SampleStandardDeviation(), tolerance);
        AssertSameDigits(name, deviation, running.SampleStandardDeviation, tolerance);

        // the values start at lag -(n - 1), so lag 1 is entry n
        Assert.Equal(autocorrelation, CrossCorrelation.Between(values, values).Values[values.Length], tolerance);
    }

    // F, and the standard deviation within the groups, which only sets the tolerance
    public static TheoryData<string, double[][], double, double> Groups => new()
    {
        // the resistance of silicon, as five instruments measured it
        {
            "SiRstv",
            [
                [196.3052, 196.1240, 196.1890, 196.2569, 196.3403],
                [196.3042, 196.3825, 196.1669, 196.3257, 196.0422],
                [196.1303, 196.2005, 196.2889, 196.0343, 196.1811],
                [196.2795, 196.1748, 196.1494, 196.1485, 195.9885],
                [196.2119, 196.1051, 196.1850, 196.0052, 196.2090]
            ],
            1.18046237440255, 0.104076068334656
        },
        // the atomic weight of silver, as two instruments measured it
        {
            "AtmWtAg",
            [
                [107.8681568, 107.8681465, 107.8681572, 107.8681785, 107.8681446, 107.8681903, 107.8681526,
                 107.8681494, 107.8681616, 107.8681587, 107.8681519, 107.8681486, 107.8681419,
                 107.8681569, 107.8681508, 107.8681672, 107.8681385, 107.8681518, 107.8681662,
                 107.8681424, 107.8681360, 107.8681333, 107.8681610, 107.8681477],
                [107.8681079, 107.8681344, 107.8681513, 107.8681197, 107.8681604, 107.8681385, 107.8681642,
                 107.8681365, 107.8681151, 107.8681082, 107.8681517, 107.8681448, 107.8681198,
                 107.8681482, 107.8681334, 107.8681609, 107.8681101, 107.8681512, 107.8681469,
                 107.8681360, 107.8681254, 107.8681261, 107.8681450, 107.8681368]
            ],
            15.946733567793, 0.000015104831444641
        },
        { "SmLs01", NineGroups(1, 21), 21, 0.1 },
        { "SmLs02", NineGroups(1, 201), 201, 0.1 },
        { "SmLs03", NineGroups(1, 2001), 2001, 0.1 },
        { "SmLs04", NineGroups(1e6, 21), 21, 0.1 },
        { "SmLs05", NineGroups(1e6, 201), 201, 0.1 },
        { "SmLs06", NineGroups(1e6, 2001), 2001, 0.1 },
        { "SmLs07", NineGroups(1e12, 21), 21, 0.1 },
        { "SmLs08", NineGroups(1e12, 201), 201, 0.1 },
        { "SmLs09", NineGroups(1e12, 2001), 2001, 0.1 }
    };

    [Theory]
    [MemberData(nameof(Groups), DisableDiscoveryEnumeration = true)]
    public void OneWayAnova_ForEachCertifiedTable_AgreesWithNist(
        string name, double[][] groups, double f, double deviationWithin)
    {
        var result = HypothesisTest.OneWayAnova(groups);

        // for SmLs07 to SmLs09, F is off by up to 7e-5, as it is with exact arithmetic on the rounded values, so a
        // tenth of Tolerance, 2e-4, is allowed. 2e-13 is for SiRstv, which is off by 9e-14 in the same way
        var tolerance = Math.Max(2e-13, Tolerance(groups[0][0], deviationWithin) / 10);
        AssertSameDigits(name, f, result.Statistic, tolerance);
        Assert.Equal(groups.Length - 1, result.NullDistribution.NumeratorDegrees);
        Assert.Equal(groups.Sum(group => group.Length) - groups.Length, result.NullDistribution.DenominatorDegrees);
    }

    /// <summary>The share by which rounding may move a spread, or a ratio of spreads.</summary>
    /// <remarks>
    /// A double keeps a value of 10000000.2 to about 1e-9, which is 1e-8 of a standard deviation of 0.1. So even exact
    /// arithmetic on the rounded values is off. The textbook shortcut, sum(x^2) - n * mean^2, squares the ratio of mean
    /// and deviation, and has no digit right.
    /// </remarks>
    private static double Tolerance(double mean, double deviation) =>
        Math.Max(1e-13, 2.2e-16 * Math.Abs(mean) / deviation);

    private static void AssertSameDigits(string name, double expected, double actual, double tolerance) =>
        Assert.True(
            Math.Abs(actual / expected - 1) <= tolerance,
            $"{name}: expected {expected}, but was {actual}, and only {tolerance:G2} of it may differ");

    /// <summary>The first value once, and then the other two in turns.</summary>
    private static double[] InTurns(double first, double second, double third, int count) =>
        [first, .. Enumerable.Range(1, count - 1).Select(i => i % 2 == 1 ? second : third)];

    /// <summary>Nine groups, around 0.4, 0.3 or 0.5 above the offset.</summary>
    private static double[][] NineGroups(double offset, int size)
    {
        int[] tenths = [4, 3, 5, 3, 5, 3, 5, 3, 5];

        // a whole number of tenths is exact, so only the division rounds, as when a program reads 1000000.4
        return [.. tenths.Select(t => InTurns(At(t), At(t - 1), At(t + 1), size))];

        double At(int t) => (offset * 10 + t) / 10;
    }

    /// <summary>The first 5,000 digits of pi, from pi / 4 = 4 * atan(1 / 5) - atan(1 / 239) (Machin, 1706).</summary>
    private static double[] DigitsOfPi()
    {
        // whole numbers with 20 digits to spare for what the divisions cut off
        var one = BigInteger.Pow(10, 5019);
        var pi = 4 * (4 * Arctangent(5) - Arctangent(239));
        double[] digits = [.. pi.ToString().Take(5000).Select(digit => digit - '0')];

        // the file of NIST has a 3 here, where pi has an 8
        digits[956] = 3;

        return digits;

        // atan(1 / n) = 1 / n - 1 / (3 * n^3) + 1 / (5 * n^5) - ...
        BigInteger Arctangent(int n)
        {
            var sum = BigInteger.Zero;
            var power = one / n;
            for (var k = 1; !power.IsZero; k += 2)
            {
                sum += k % 4 == 1 ? power / k : -power / k;
                power /= n * n;
            }

            return sum;
        }
    }
}
