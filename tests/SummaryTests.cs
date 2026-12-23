using System.Reflection;
using System.Xml.Linq;

namespace Covary.Tests;

/// <summary>Every test project beside this file compiles it, and checks the package that it tests.</summary>
public class SummaryTests
{
    [Fact]
    public void PublicTypes_AllHaveASummary()
    {
        // Covary.Data.Tests has a copy of Covary.Data.dll beside it, and of the comments in Covary.Data.xml
        var package = Assembly.GetExecutingAssembly().GetName().Name!.Replace(".Tests", "");
        var documented = XDocument.Load(Path.Combine(AppContext.BaseDirectory, package + ".xml"))
            .Descendants("member")
            .Where(member => member.Element("summary") is not null)
            .Select(member => member.Attribute("name")!.Value);

        // the compiler nests a type of its own in a class for each extension block
        var types = Assembly.Load(package).GetExportedTypes().Where(type => !type.IsNested);
        var missing = types.Select(type => $"T:{type.FullName}").Except(documented);

        Assert.True(!missing.Any(), $"Write a summary for {string.Join(", ", missing)}");
    }
}
