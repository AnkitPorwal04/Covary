using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class KernelSettingsTests
{
    public static TheoryData<string, Func<double, Kernel>> Settings => new()
    {
        { "lengthScale", value => new Rbf(value, 1) },
        { "variance", value => new Rbf(1, value) },
        { "lengthScale", value => new Matern12(value, 1) },
        { "variance", value => new Matern12(1, value) },
        { "lengthScale", value => new Matern32(value, 1) },
        { "variance", value => new Matern32(1, value) },
        { "lengthScale", value => new Matern52(value, 1) },
        { "variance", value => new Matern52(1, value) },
        { "lengthScale", value => new Periodic(value, 1, 1) },
        { "period", value => new Periodic(1, value, 1) },
        { "variance", value => new Periodic(1, 1, value) },
        { "lengthScale", value => new RationalQuadratic(value, 1, 1) },
        { "alpha", value => new RationalQuadratic(1, value, 1) },
        { "variance", value => new RationalQuadratic(1, 1, value) },
        { "slopeVariance", value => new Linear(value, 1, center: 0) },
        { "interceptVariance", value => new Linear(1, value, center: 0) }
    };

    [Theory]
    [MemberData(nameof(Settings))]
    public void Constructor_WhenSettingIsNotFiniteAndPositive_ThrowsNamingIt(string name, Func<double, Kernel> create)
    {
        double[] unusable = [0, -1, double.NaN, double.PositiveInfinity];

        foreach (var value in unusable)
        {
            Assert.Throws<ArgumentOutOfRangeException>(name, () => create(value));
        }
    }

    [Fact]
    public void Properties_WhenKernelIsCreated_ReturnTheMatchingSettings()
    {
        var rbf = new Rbf(2, 3);
        var matern12 = new Matern12(2, 3);
        var matern32 = new Matern32(2, 3);
        var matern52 = new Matern52(2, 3);
        var periodic = new Periodic(2, 3, 4);
        var rationalQuadratic = new RationalQuadratic(2, 3, 4);
        var linear = new Linear(2, 3, center: 0);

        Assert.Equal((2, 3), (rbf.LengthScales[0], rbf.Variance));
        Assert.Equal((2, 3), (matern12.LengthScales[0], matern12.Variance));
        Assert.Equal((2, 3), (matern32.LengthScales[0], matern32.Variance));
        Assert.Equal((2, 3), (matern52.LengthScales[0], matern52.Variance));
        Assert.Equal((2, 3, 4), (periodic.LengthScale, periodic.Period, periodic.Variance));
        Assert.Equal(
            (2, 3, 4),
            (rationalQuadratic.LengthScales[0], rationalQuadratic.Alpha, rationalQuadratic.Variance));
        Assert.Equal((2, 3), (linear.SlopeVariance, linear.InterceptVariance));
    }
}
