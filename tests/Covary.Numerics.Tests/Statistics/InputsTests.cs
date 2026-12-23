using System.Globalization;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;
using static Covary.Numerics.Tests.LinearAlgebra.MatrixAssertions;

namespace Covary.Numerics.Tests.Statistics;

public class InputsTests
{
    private readonly House[] _houses =
    [
        new("morley", 900, 2),
        new("headingley", 1200, 3),
        new("roundhay", 1500, 4),
        new("morley", 800, 1)
    ];

    [Fact]
    public void Matrix_WhenGivenWorkedExample_HasARowForEachRecordAndAColumnForEachCategory()
    {
        var inputs = AllInputs();

        Assert.Equal(
            ["area", "bedrooms", "district = headingley", "district = morley", "district = roundhay"],
            inputs.ColumnNames);
        AssertRows(
            inputs.ToMatrix(),
            [900, 2, 0, 1, 0],
            [1200, 3, 1, 0, 0],
            [1500, 4, 0, 0, 1],
            [800, 1, 0, 1, 0]);
    }

    [Fact]
    public void Row_WhenRecordIsNew_UsesTheSameColumns()
    {
        Assert.Equal([1000, 5, 0, 0, 1], AllInputs().Row(new House("roundhay", 1000, 5)));
    }

    [Fact]
    public void Category_WhenOneIsLeftOut_GivesItsRecordsOnlyZeros()
    {
        var inputs = new Inputs<House>(_houses).Category("district", house => house.District, leaveOut: "morley");

        Assert.Equal(["district = headingley", "district = roundhay"], inputs.ColumnNames);
        AssertRows(inputs.ToMatrix(), [0, 0], [1, 0], [0, 1], [0, 0]);
        Assert.Equal([0, 0], inputs.Row(new House("morley", null, null)));
    }

    [Fact]
    public void ColumnsOf_WhenGivenANumberOrACategory_IsWhereItsColumnsAre()
    {
        var inputs = AllInputs();

        Assert.Equal(0..1, inputs.ColumnsOf("area"));
        Assert.Equal(1..2, inputs.ColumnsOf("bedrooms"));
        Assert.Equal(2..5, inputs.ColumnsOf("district"));
    }

    [Fact]
    public void ColumnsOf_WhenACategoryIsLeftOut_FindsTheInputsAfterIt()
    {
        var inputs = new Inputs<House>(_houses)
            .Category("district", house => house.District, leaveOut: "morley")
            .Number("area", house => house.Area);

        Assert.Equal(0..2, inputs.ColumnsOf("district"));
        Assert.Equal(2..3, inputs.ColumnsOf("area"));
    }

    [Fact]
    public void ColumnsOf_WhenGivenToTestSlopes_AsksWhetherTheDistrictMatters()
    {
        // the districts have means of 2, 3 and 7, so this is the analysis of variance of three groups
        (string District, double Price)[] sales =
            [("morley", 1), ("morley", 3), ("headingley", 2), ("headingley", 4), ("roundhay", 6), ("roundhay", 8)];
        var inputs = new Inputs<(string District, double Price)>(sales)
            .Category("district", sale => sale.District, leaveOut: "morley");
        var fit = LinearRegression.Fit(inputs.ToMatrix(), [.. sales.Select(sale => sale.Price)]);

        var test = fit.TestSlopes(inputs.ColumnsOf("district"));

        Assert.Equal(HypothesisTest.OneWayAnova([[1, 3], [2, 4], [6, 8]]).PValue, test.PValue, 1e-14);
    }

    [Theory]
    [InlineData("District")]
    [InlineData("district = morley")]
    public void ColumnsOf_WhenThereIsNoSuchInput_ListsThem(string name)
    {
        var error = Assert.Throws<ArgumentException>("name", () => AllInputs().ColumnsOf(name));

        Assert.Equal(
            $"There is no input called '{name}'. There are: area, bedrooms, district (Parameter 'name')",
            error.Message);
    }

    [Fact]
    public void Fit_WhenTheOnlyInputIsACategory_FindsTheDifferencesOfTheMeans()
    {
        // the mean price is 11 in morley, 23 in headingley and 40 in roundhay
        House[] houses =
        [
            new("morley"), new("morley"), new("headingley"), new("headingley"), new("roundhay"), new("roundhay")
        ];
        double[] prices = [10, 12, 20, 26, 39, 41];
        var inputs = new Inputs<House>(houses).Category("district", house => house.District, leaveOut: "morley");

        var fit = LinearRegression.Fit(inputs.ToMatrix(), prices);

        Assert.Equal(11, fit.Intercept, 1e-13);
        AssertClose([23 - 11, 40 - 11], fit.Slopes, 1e-13);
        Assert.Equal(40, fit.Predict(inputs.Row(new House("roundhay"))), 1e-13);
    }

    [Fact]
    public void Fit_WhenYIsACountOrAYesOrNo_ComparesTheGroupsByTheirRatio()
    {
        // on a weekday the mean count is 2, and 1 day in 4 has rain. At a weekend they are 8, and 3 in 4
        string[] days = [.. Enumerable.Repeat("weekday", 4), .. Enumerable.Repeat("weekend", 4)];
        int[] counts = [1, 2, 3, 2, 8, 6, 10, 8];
        bool[] rain = [true, false, false, false, true, true, true, false];
        var inputs = new Inputs<string>(days).Category("day", day => day, leaveOut: "weekday");

        var count = PoissonRegression.Fit(inputs.ToMatrix(), counts);
        var chance = LogisticRegression.Fit(inputs.ToMatrix(), rain);

        // the means differ by a factor of 8 / 2, and the odds by a factor of (3 / 1) / (1 / 3)
        Assert.Equal(4, Math.Exp(count.Slopes[0]), 1e-9);
        Assert.Equal(9, Math.Exp(chance.Slopes[0]), 1e-9);
        Assert.Equal(8, count.Predict(inputs.Row("weekend")), 1e-9);
        Assert.Equal(0.25, chance.Predict(inputs.Row("weekday")), 1e-9);
    }

    [Fact]
    public void Fit_WhenAnotherCategoryIsLeftOut_GivesTheSameLine()
    {
        House[] houses = [.. _houses, new("headingley", 1000, 2), new("roundhay", 1100, 3), new("morley", 950, 3)];
        double[] prices = [150, 260, 390, 140, 230, 310, 170];

        var (noMorley, noMorleyFit) = FitWithout("morley");
        var (noRoundhay, noRoundhayFit) = FitWithout("roundhay");

        AssertClose(noMorleyFit.Residuals.AsSpan(), noRoundhayFit.Residuals, 1e-10);
        Assert.Equal(noMorleyFit.Slopes[0], noRoundhayFit.Slopes[0], 1e-12); // the slope of the area

        var house = new House("headingley", 1300);
        Assert.Equal(noMorleyFit.Predict(noMorley.Row(house)), noRoundhayFit.Predict(noRoundhay.Row(house)), 1e-10);

        (Inputs<House>, LinearRegression) FitWithout(string district)
        {
            var inputs = new Inputs<House>(houses)
                .Number("area", house => house.Area)
                .Category("district", house => house.District, leaveOut: district);

            return (inputs, LinearRegression.Fit(inputs.ToMatrix(), prices));
        }
    }

    [Theory]
    [InlineData(2, 10)]
    [InlineData(7, 100)]
    [InlineData(40, 500)]
    public void Fit_WhenNoCategoryIsLeftOut_Throws(int categories, int count)
    {
        // adding to the intercept and taking the same from every slope gives the same line, so there is no answer
        var inputs = new Inputs<int>([.. Enumerable.Range(0, count)])
            .Number("size", i => 1e6 * Math.Sin(i))
            .Category("group", i => $"{i % categories}");
        var y = Enumerable.Range(0, count).Select(i => Math.Cos(i)).ToArray();
        var x = inputs.ToMatrix();

        Action[] fits =
        [
            () => LinearRegression.Fit(x, y),
            () => LinearRegression.Fit(x, y, [.. y.Select(value => 2 + value)]),
            () => LogisticRegression.Fit(x, [.. y.Select(value => value > 0)]),
            () => PoissonRegression.Fit(x, [.. y.Select(value => value > 0 ? 1 : 0)])
        ];
        foreach (var fit in fits)
        {
            var error = Assert.Throws<CalculationException>(fit);
            Assert.EndsWith("If there is a column for every category, leave one category out", error.Message);
        }
    }

    [Fact]
    public void Matrix_WhenAnInputIsAddedLater_StaysTheSame()
    {
        var area = new Inputs<House>(_houses).Number("area", house => house.Area);
        var areaAndBedrooms = area.Number("bedrooms", house => house.Bedrooms);

        Assert.Equal(["area"], area.ColumnNames);
        Assert.Equal(1, area.ToMatrix().Columns);
        Assert.Equal(["area", "bedrooms"], areaAndBedrooms.ColumnNames);
    }

    [Fact]
    public void Matrix_WhenTheListChangesLater_StaysTheSame()
    {
        List<House> houses = [.. _houses];
        var inputs = new Inputs<House>(houses).Category("district", house => house.District);

        houses.Add(new House("bramley"));

        Assert.Equal(4, inputs.ToMatrix().Rows);
    }

    [Fact]
    public void Category_WhenRecordsAreInAnotherOrderOrCulture_KeepsTheOrderOfTheColumns()
    {
        // by character code, B comes before a. English puts a first, and puts \u00e4 before z, but Swedish after it
        string[] names = ["\u00e4", "a", "z", "B"];
        var before = CultureInfo.CurrentCulture;

        try
        {
            foreach (var culture in new[] { "en-GB", "sv-SE" })
            {
                CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo(culture);

                Assert.Equal(["x = B", "x = a", "x = z", "x = \u00e4"], NamesOf(names));
                Assert.Equal(["x = B", "x = a", "x = z", "x = \u00e4"], NamesOf([.. names.Reverse()]));
            }
        }
        finally
        {
            CultureInfo.CurrentCulture = before;
        }

        static string[] NamesOf(string[] records) =>
            new Inputs<string>(records).Category("x", record => record).ColumnNames;
    }

    [Fact]
    public void Category_WhenGivenABoolOrAnEnum_UsesItsName()
    {
        var inputs = new Inputs<(bool Garage, DayOfWeek Sold)>([(true, DayOfWeek.Monday), (false, DayOfWeek.Friday)])
            .Category("garage", house => house.Garage.ToString(), leaveOut: "False")
            .Category("sold", house => house.Sold.ToString());

        Assert.Equal(["garage = True", "sold = Friday", "sold = Monday"], inputs.ColumnNames);
        AssertRows(inputs.ToMatrix(), [1, 0, 1], [0, 1, 0]);
    }

    [Fact]
    public void Category_WhenThereIsOnlyOne_GivesAColumnOfOnes()
    {
        var inputs = new Inputs<House>([new("morley"), new("morley")]).Category("district", house => house.District);

        AssertRows(inputs.ToMatrix(), [1], [1]);
    }

    [Fact]
    public void Category_WhenTheOnlyOneIsLeftOut_Throws()
    {
        var inputs = new Inputs<House>([new("morley"), new("morley")]);

        var error = Assert.Throws<ArgumentException>(
            "leaveOut", () => inputs.Category("district", house => house.District, leaveOut: "morley"));

        Assert.StartsWith("'district' is 'morley' in every record, so leaving it out leaves no columns", error.Message);
    }

    [Theory]
    [InlineData("bramley")]
    [InlineData("Morley")]
    [InlineData("morley ")]
    public void Category_WhenNotLearned_ThrowsListingTheKnownOnes(string district)
    {
        var inRow = Assert.Throws<ArgumentException>("record", () => AllInputs().Row(new House(district, 1000, 3)));
        var inLeaveOut = Assert.Throws<ArgumentException>(
            "leaveOut",
            () => new Inputs<House>(_houses).Category("district", house => house.District, leaveOut: district));

        Assert.StartsWith(
            $"'district' is '{district}' in the new record, which is not one of its categories: " +
            "headingley, morley, roundhay",
            inRow.Message);
        Assert.StartsWith(
            $"'{district}' is not one of the categories of 'district': headingley, morley, roundhay",
            inLeaveOut.Message);
    }

    [Theory]
    [InlineData("MORLEY")]
    [InlineData("morley ")]
    [InlineData("mor ley")]
    [InlineData("morley\t")]
    [InlineData("morley\r")]
    [InlineData("morley\u00a0")] // a non-breaking space
    public void Category_WhenTwoDifferOnlyInCapitalsOrSpaces_Throws(string district)
    {
        var inputs = new Inputs<House>([.. _houses, new(district)]);

        var error = Assert.Throws<ArgumentException>(
            "value", () => inputs.Category("district", house => house.District));

        Assert.Contains("differ only in capitals or spaces", error.Message);
        Assert.Contains("'morley'", error.Message);
        Assert.Contains($"'{district}'", error.Message);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData(" ")]
    public void Category_WhenAValueIsMissing_NamesTheInputAndTheRecord(string? district)
    {
        var inRecords = Assert.Throws<ArgumentException>(
            () => new Inputs<House>([.. _houses, new(district)]).Category("district", house => house.District));
        var inRow = Assert.Throws<ArgumentException>("record", () => AllInputs().Row(new House(district, 1000, 3)));

        Assert.Equal(
            "'district' is missing in records[4]. To leave out such records, call SkipMissing first",
            inRecords.Message);
        Assert.StartsWith("'district' is missing in the new record", inRow.Message);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void Number_WhenAValueIsMissingOrNotFinite_NamesTheInputAndTheRecord(double? area)
    {
        var (problem, rule) = area is null ? ("missing", "") : ($"{area}", ", but must be finite");
        var hint = area is null or double.NaN ? ". To leave out such records, call SkipMissing first" : "";
        var bad = new House("morley", area);
        var inputs = new Inputs<House>([.. _houses, bad]).Number("area", house => house.Area);

        var inMatrix = Assert.Throws<ArgumentException>(() => inputs.ToMatrix());
        var inRow = Assert.Throws<ArgumentException>("record", () => inputs.Row(bad));

        Assert.Equal($"'area' is {problem} in records[4]{rule}{hint}", inMatrix.Message);
        Assert.StartsWith($"'area' is {problem} in the new record{rule}", inRow.Message);
        Assert.DoesNotContain("SkipMissing", inRow.Message);
    }

    [Fact]
    public void Number_WhenTheNameIsTaken_Throws()
    {
        var inputs = new Inputs<House>(_houses).Number("size", house => house.Area);

        var number = Assert.Throws<ArgumentException>("name", () => inputs.Number("size", house => house.Bedrooms));
        var category = Assert.Throws<ArgumentException>("name", () => inputs.Category("size", house => house.District));

        Assert.StartsWith("There is already an input called 'size'", number.Message);
        Assert.StartsWith("There is already an input called 'size'", category.Message);
    }

    [Fact]
    public void Number_WhenTheNameIsThatOfACategoryColumn_Throws()
    {
        var district = new Inputs<House>(_houses).Category("district", house => house.District);
        var number = new Inputs<House>(_houses).Number("district = morley", house => house.Area);

        var second = Assert.Throws<ArgumentException>(
            "name", () => district.Number("district = morley", house => house.Area));
        Assert.StartsWith("There is already a column called 'district = morley'", second.Message);
        Assert.Throws<ArgumentException>("name", () => number.Category("district", house => house.District));
    }

    [Fact]
    public void Methods_WhenAnArgumentIsNull_ThrowNamingIt()
    {
        var inputs = new Inputs<House>(_houses);

        Assert.Throws<ArgumentNullException>("records", () => new Inputs<House>(null!));
        Assert.Throws<ArgumentNullException>("name", () => inputs.Number(null!, house => house.Area));
        Assert.Throws<ArgumentNullException>("name", () => inputs.Category(null!, house => house.District));
        Assert.Throws<ArgumentNullException>("name", () => inputs.ColumnsOf(null!));
        Assert.Throws<ArgumentNullException>("value", () => inputs.Number("area", null!));
        Assert.Throws<ArgumentNullException>("value", () => inputs.Category("district", null!));
    }

    [Fact]
    public void Matrix_WhenThereAreNoInputs_ThrowsInvalidOperationException()
    {
        var inputs = new Inputs<House>(_houses);
        inputs.Number("area", house => house.Area); // the result is not used, so nothing was added

        var error = Assert.Throws<InvalidOperationException>(() => inputs.ToMatrix());

        Assert.Equal(
            "There are no inputs. Number and Category return a new Inputs, so use the one they return", error.Message);
        Assert.Throws<InvalidOperationException>(() => inputs.Row(_houses[0]));
        Assert.Throws<InvalidOperationException>(() => inputs.ColumnsOf("area"));
    }

    [Fact]
    public void Constructor_WhenThereAreNoRecords_Throws()
    {
        var error = Assert.Throws<ArgumentException>("records", () => new Inputs<House>([]));

        Assert.StartsWith("At least one record is required", error.Message);
    }

    private Inputs<House> AllInputs() => new Inputs<House>(_houses)
        .Number("area", house => house.Area)
        .Number("bedrooms", house => house.Bedrooms)
        .Category("district", house => house.District);

    private sealed record House(string? District, double? Area = null, int? Bedrooms = null);
}
