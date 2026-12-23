using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class KernelLogSettingsTests
{
    public static TheoryData<Kernel> Kernels =>
    [
        new Rbf(1, 1),
        new Matern12(1, 1),
        new Matern32(1, 1),
        new Matern52(1, 1),
        new Periodic(1, 1, 1),
        new RationalQuadratic(1, 1, 1),
        new Linear(1, 1, center: 0)
    ];

    [Theory]
    [MemberData(nameof(Kernels))]
    public void WithLogSettings_WhenSettingCountIsWrong_ThrowsArgumentException(Kernel kernel)
    {
        Assert.Throws<ArgumentException>(() => kernel.WithLogSettings(new Vector<double>(kernel.SettingCount + 1)));
        Assert.Throws<ArgumentException>(() => kernel.WithLogSettings(new Vector<double>(kernel.SettingCount - 1)));
    }
}
