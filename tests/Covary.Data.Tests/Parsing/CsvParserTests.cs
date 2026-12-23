using Covary.Data.Parsing;

namespace Covary.Data.Tests.Parsing;

public class CsvParserTests
{
    [Fact]
    public void ReadRecord_WhenFieldsAreQuoted_KeepsCommasQuotesAndLineBreaks()
    {
        // written out, the file is:
        // Leeds,"Leeds, UK","a ""big"" city","two
        // lines"
        var records = ReadAll("Leeds,\"Leeds, UK\",\"a \"\"big\"\" city\",\"two\nlines\"\n");

        Assert.Equal([["Leeds", "Leeds, UK", "a \"big\" city", "two\nlines"]], records);
    }

    [Theory]
    [InlineData("a,b\nc,d\n")]
    [InlineData("a,b\r\nc,d\r\n")]
    [InlineData("a,b\r\nc,d")]
    [InlineData("a,b\n\"c\",\"d\"")]
    public void ReadRecord_WhenLineBreaksDiffer_ReturnsTheSameRecords(string text)
    {
        Assert.Equal([["a", "b"], ["c", "d"]], ReadAll(text));
    }

    [Fact]
    public void ReadRecord_WhenFieldsHaveSemicolonsOrTabs_DoesNotSplitThem()
    {
        Assert.Equal([["Leeds; York", "a\tb"]], ReadAll("Leeds; York,a\tb\n"));
    }

    [Fact]
    public void ReadRecord_WhenLineBreakIsQuoted_KeepsItsCarriageReturn()
    {
        Assert.Equal([["a\r\nb"]], ReadAll("\"a\r\nb\"\r\n"));
    }

    [Theory]
    [InlineData("a,,\n")]
    [InlineData("a,,\r\n")]
    [InlineData("a,,")]
    public void ReadRecord_WhenLastFieldsAreEmpty_ReturnsThemAsNull(string text)
    {
        Assert.Equal([["a", null, null]], ReadAll(text));
    }

    [Theory]
    [InlineData("\"\"", "")]
    [InlineData("\"\"\"\"", "\"")]
    [InlineData("\"\"\"a\"\"\"", "\"a\"")]
    [InlineData(" a ", " a ")]
    public void ReadRecord_WhenFieldIsUnusual_ReturnsItsExactText(string text, string expected)
    {
        Assert.Equal([[expected]], ReadAll(text));
    }

    [Fact]
    public void ReadRecord_WhenLineIsBlank_ReturnsOneNullField()
    {
        Assert.Equal([["a"], [null], ["b"]], ReadAll("a\n\nb\n"));
    }

    [Fact]
    public void ReadRecord_WhenInputIsEmpty_ReturnsNothing()
    {
        Assert.Empty(ReadAll(""));
    }

    [Fact]
    public void ReadRecord_WhenTextHasByteOrderMarks_SkipsOnlyTheOneAtTheStart()
    {
        var records = ReadAll("\uFEFF\"a\",\uFEFFb\n\uFEFFc\n");

        // one string at a time, because xunit ignores the mark when it compares strings inside a collection
        Assert.Equal("a", records[0][0]);
        Assert.Equal("\uFEFFb", records[0][1]);
        Assert.Equal("\uFEFFc", records[1][0]);
    }

    [Theory]
    [InlineData("a\n\"b,c\nd\n", "Record 2: a quoted field is never closed")]
    [InlineData("a\n\"b\"c\n", "Record 2: a closing quote must be followed by a comma or a line break")]
    [InlineData("a\n\"b\" ,c\n", "Record 2: a closing quote must be followed by a comma or a line break")]
    [InlineData("a\n5\" pipe\n", "Record 2: only a field that starts with a quote can contain one")]
    [InlineData("a\n1, \"2\"\n", "Record 2: only a field that starts with a quote can contain one")]
    [InlineData("a\nb\rc\n", "Record 2: a carriage return must be followed by a line feed")]
    public void ReadRecord_WhenTextIsMalformed_ThrowsNamingTheRecord(string text, string message)
    {
        var error = Assert.Throws<InvalidDataException>(() => ReadAll(text));

        Assert.Equal(message, error.Message);
    }

    private static List<string?[]> ReadAll(string text)
    {
        var parser = new CsvParser(new StringReader(text));
        var records = new List<string?[]>();
        while (parser.ReadRecord() is { } record)
        {
            records.Add(record);
        }

        return records;
    }
}
