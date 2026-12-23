using System.Numerics;
using Covary.Numerics.Arithmetic;

namespace Covary.Numerics.Tests.Arithmetic;

public class WholeNumbersTests
{
    [Theory]
    [InlineData(12, 18, 6)] // 12 = 6 * 2 and 18 = 6 * 3
    [InlineData(18, 12, 6)]
    [InlineData(5, 15, 5)]
    [InlineData(8, 9, 1)] // 2 * 2 * 2 and 3 * 3 share nothing
    [InlineData(-12, 18, 6)]
    [InlineData(12, -18, 6)]
    [InlineData(-12, 0, 12)] // every number divides 0
    [InlineData(0, 12, 12)]
    [InlineData(0, 0, 0)]
    public void GreatestCommonDivisor_WhenNumbersAreSmall_MatchesHandWorking(int a, int b, int expected)
    {
        Assert.Equal(expected, WholeNumbers.GreatestCommonDivisor(a, b));
    }

    [Fact]
    public void GreatestCommonDivisor_WhenNumbersAreLong_AgreesWithDotNet()
    {
        // 2^200 * 3^50 and 2^60 * 3^90 share 2^60 * 3^50
        var a = BigInteger.Pow(2, 200) * BigInteger.Pow(3, 50);
        var b = BigInteger.Pow(2, 60) * BigInteger.Pow(3, 90);

        Assert.Equal(BigInteger.Pow(2, 60) * BigInteger.Pow(3, 50), WholeNumbers.GreatestCommonDivisor(a, b));
        Assert.Equal(BigInteger.GreatestCommonDivisor(a + 1, b + 1), WholeNumbers.GreatestCommonDivisor(a + 1, b + 1));
    }

    [Theory]
    [InlineData(4, 6, 12)] // 4, 8, 12 and 6, 12
    [InlineData(12, 18, 36)] // 12, 24, 36 and 18, 36
    [InlineData(5, 15, 15)]
    [InlineData(8, 9, 72)] // they share no factor, so it is 8 * 9
    [InlineData(-4, 6, 12)]
    [InlineData(0, 6, 0)]
    [InlineData(0, 0, 0)]
    public void LeastCommonMultiple_WhenNumbersAreSmall_MatchesHandWorking(int a, int b, int expected)
    {
        Assert.Equal(expected, WholeNumbers.LeastCommonMultiple(a, b));
    }

    [Fact]
    public void LeastCommonMultiple_TimesTheGreatestCommonDivisor_IsTheProduct()
    {
        for (var a = 1; a <= 60; a++)
        {
            for (var b = 1; b <= 60; b++)
            {
                var product = WholeNumbers.GreatestCommonDivisor(a, b) * WholeNumbers.LeastCommonMultiple(a, b);
                Assert.Equal(a * b, product);
            }
        }
    }

    [Theory]
    [InlineData(2, true)] // the only even prime
    [InlineData(3, true)]
    [InlineData(4, false)]
    [InlineData(37, true)]
    [InlineData(49, false)] // 7 * 7, so the square root has to be tried as well
    [InlineData(91, false)] // 7 * 13
    [InlineData(1, false)]
    [InlineData(0, false)]
    [InlineData(-7, false)]
    [InlineData(1_000_003L * 1_000_003L, false)]
    [InlineData(long.MaxValue, false)] // 7 divides it
    public void IsPrime_WhenNumberIsKnown_MatchesHandWorking(long number, bool expected)
    {
        Assert.Equal(expected, WholeNumbers.IsPrime(number));
    }

    [Theory]
    [InlineData(360, "2 * 2 * 2 * 3 * 3 * 5")]
    [InlineData(84, "2 * 2 * 3 * 7")]
    [InlineData(37, "37")]
    [InlineData(49, "7 * 7")]
    [InlineData(2, "2")]
    [InlineData(1, "")]
    [InlineData(1_000_003L * 1_000_003L, "1000003 * 1000003")]
    [InlineData(long.MaxValue, "7 * 7 * 73 * 127 * 337 * 92737 * 649657")]
    public void PrimeFactors_WhenNumberIsKnown_ListsThemSmallestFirst(long number, string expected)
    {
        Assert.Equal(expected, string.Join(" * ", WholeNumbers.PrimeFactors(number)));
    }

    [Fact]
    public void PrimeFactors_WhenCounted_GiveThePowers()
    {
        var powers = WholeNumbers.PrimeFactors(360).CountBy(prime => prime).Select(p => $"{p.Key}^{p.Value}");

        Assert.Equal("2^3 * 3^2 * 5^1", string.Join(" * ", powers));
    }

    [Theory]
    [InlineData(0)] // every number divides 0, so the list would never end
    [InlineData(-12)]
    public void PrimeFactors_WhenNumberIsBelowOne_ThrowsArgumentOutOfRangeException(long number)
    {
        Assert.Throws<ArgumentOutOfRangeException>("number", () => WholeNumbers.PrimeFactors(number));
    }

    [Fact]
    public void PrimeFactors_ArePrimesThatMultiplyBackToTheNumber()
    {
        for (var number = 1; number <= 2000; number++)
        {
            var factors = WholeNumbers.PrimeFactors(number);

            Assert.All(factors, factor => Assert.True(WholeNumbers.IsPrime(factor)));
            Assert.Equal(number, factors.Aggregate(1L, (product, factor) => product * factor));
        }
    }

    [Fact]
    public void PrimeFactors_WhenSharedByTwoNumbers_GiveTheDivisorAndTheMultiple()
    {
        // 60 = 2 * 2 * 3 * 5 and 72 = 2 * 2 * 2 * 3 * 3
        // both have 2 * 2 * 3 = 12, and 72 has 2 * 3 more, so the smallest number with all of them is 60 * 6 = 360
        var onlyIn72 = WholeNumbers.PrimeFactors(72).ToList();
        var shared = new List<long>();
        foreach (var prime in WholeNumbers.PrimeFactors(60))
        {
            if (onlyIn72.Remove(prime)) shared.Add(prime);
        }

        Assert.Equal([2, 2, 3], shared);
        Assert.Equal([2, 3], onlyIn72);
        Assert.Equal(12, WholeNumbers.GreatestCommonDivisor(60, 72));
        Assert.Equal(360, WholeNumbers.LeastCommonMultiple(60, 72));
    }

    [Theory]
    [InlineData(30, new[] { 2, 3, 5, 7, 11, 13, 17, 19, 23, 29 })]
    [InlineData(25, new[] { 2, 3, 5, 7, 11, 13, 17, 19, 23 })] // 25 = 5 * 5 is the first that only 5 crosses out
    [InlineData(3, new[] { 2, 3 })] // the limit counts
    [InlineData(2, new[] { 2 })]
    [InlineData(1, new int[0])]
    [InlineData(0, new int[0])]
    [InlineData(-5, new int[0])]
    public void PrimesUpTo_WhenLimitIsSmall_MatchesHandWorking(int limit, int[] expected)
    {
        Assert.Equal(expected, WholeNumbers.PrimesUpTo(limit));
    }

    [Fact]
    public void PrimesUpTo_AgreesWithTestingEachNumber()
    {
        var tested = Enumerable.Range(0, 100_001).Where(number => WholeNumbers.IsPrime(number));

        Assert.Equal(tested, WholeNumbers.PrimesUpTo(100_000));
    }

    [Fact]
    public void PrimesUpTo_WhenLimitIsAMillion_FindsTheKnownCount()
    {
        // there are 78,498 primes below a million
        Assert.Equal(78_498, WholeNumbers.PrimesUpTo(1_000_000).Length);
    }

    [Theory]
    [InlineData(0, "1")]
    [InlineData(1, "1")]
    [InlineData(3, "6")] // ABC ACB BAC BCA CAB CBA
    [InlineData(5, "120")]
    [InlineData(25, "15511210043330985984000000")] // from Python's math.factorial, as is the next
    [InlineData(52, "80658175170943878571660636856403766975289505440883277824000000000000")]
    public void Factorial_WhenValueIsKnown_IsExact(int items, string expected)
    {
        Assert.Equal(BigInteger.Parse(expected), WholeNumbers.Factorial(items));
    }

    [Theory]
    [InlineData(5, 1, 5)]
    [InlineData(5, 3, 60)] // 5 * 4 * 3
    [InlineData(5, 0, 1)] // one way to choose nothing
    [InlineData(5, 5, 120)] // 5!
    [InlineData(0, 0, 1)]
    [InlineData(3, 5, 0)]
    [InlineData(52, 5, 311875200)] // five cards dealt in order: 52 * 51 * 50 * 49 * 48
    public void Permutations_WhenNumbersAreSmall_MatchesHandWorking(int items, int chosen, int expected)
    {
        Assert.Equal(expected, WholeNumbers.Permutations(items, chosen));
    }

    [Theory]
    [InlineData(5, 1, 5)]
    [InlineData(5, 3, 10)] // 60 permutations, with each group in 3! = 6 orders
    [InlineData(5, 0, 1)]
    [InlineData(5, 5, 1)]
    [InlineData(0, 0, 1)]
    [InlineData(3, 5, 0)]
    [InlineData(52, 5, 2598960)] // poker hands
    public void Combinations_WhenNumbersAreSmall_MatchesHandWorking(int items, int chosen, int expected)
    {
        Assert.Equal(expected, WholeNumbers.Combinations(items, chosen));
    }

    [Fact]
    public void PermutationsAndCombinations_CountTheChoicesInAList()
    {
        var pairs = from first in "ABCD" from second in "ABCD" where first != second select $"{first}{second}";
        var inOrder = pairs.ToList();
        var anyOrder = inOrder.Where(pair => pair[0] < pair[1]).ToList();

        Assert.Equal("AB AC AD BA BC BD CA CB CD DA DB DC", string.Join(" ", inOrder));
        Assert.Equal("AB AC AD BC BD CD", string.Join(" ", anyOrder));
        Assert.Equal(inOrder.Count, WholeNumbers.Permutations(4, 2));
        Assert.Equal(anyOrder.Count, WholeNumbers.Combinations(4, 2));
    }

    [Fact]
    public void Combinations_MatchPascalsTriangle()
    {
        // each number is the sum of the two above it: 1 2 1 -> 1 3 3 1 -> 1 4 6 4 1
        BigInteger[] row = [1];
        for (var items = 0; items <= 70; items++)
        {
            for (var chosen = 0; chosen <= items; chosen++)
            {
                Assert.Equal(row[chosen], WholeNumbers.Combinations(items, chosen));
            }

            row = [1, .. row.Zip(row.Skip(1), (left, right) => left + right), 1];
        }
    }

    [Fact]
    public void Combinations_OfEverySize_AddUpToAPowerOfTwo()
    {
        // each of the 100 items is taken or left, which makes 2 * 2 * ... * 2 choices
        var total = BigInteger.Zero;
        for (var chosen = 0; chosen <= 100; chosen++)
        {
            total += WholeNumbers.Combinations(100, chosen);
        }

        Assert.Equal(BigInteger.Pow(2, 100), total);
    }

    [Theory]
    [InlineData(100, 50, "100891344545564193334812497256")] // these three are from Python's math.comb
    [InlineData(int.MaxValue, 2, "2305843005992468481")]
    [InlineData(int.MaxValue, int.MaxValue - 2, "2305843005992468481")] // choosing which 2 to leave out
    public void Combinations_WhenNumbersAreLarge_AreExact(int items, int chosen, string expected)
    {
        Assert.Equal(BigInteger.Parse(expected), WholeNumbers.Combinations(items, chosen));
    }

    [Fact]
    public void Combinations_OfAThousandItems_ArePermutationsWithoutTheOrder()
    {
        var expected = WholeNumbers.Permutations(1000, 500) / WholeNumbers.Factorial(500);

        Assert.Equal(expected, WholeNumbers.Combinations(1000, 500));
        Assert.StartsWith("27028824094543656951", expected.ToString()); // 300 digits, from Python's math.comb
        Assert.Equal(300, expected.ToString().Length);
    }

    [Fact]
    public void Counting_WhenANumberIsNegative_ThrowsArgumentOutOfRangeException()
    {
        Assert.Throws<ArgumentOutOfRangeException>("items", () => WholeNumbers.Factorial(-1));
        Assert.Throws<ArgumentOutOfRangeException>("items", () => WholeNumbers.Permutations(-1, 0));
        Assert.Throws<ArgumentOutOfRangeException>("chosen", () => WholeNumbers.Permutations(5, -1));
        Assert.Throws<ArgumentOutOfRangeException>("items", () => WholeNumbers.Combinations(-1, 0));
        Assert.Throws<ArgumentOutOfRangeException>("chosen", () => WholeNumbers.Combinations(5, -1));
    }
}
