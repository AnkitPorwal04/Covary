using Covary.GaussianProcesses.Kernels;

namespace Covary.GaussianProcesses.Tests.Kernels;

public class KernelInputCountTests
{
    public static TheoryData<Kernel> OneInputKernels =>
    [
        new Rbf(1, 2),
        new Matern12(1, 2),
        new Matern32(1, 2),
        new Matern52(1, 2),
        new Periodic(1, 3, 2),
        new RationalQuadratic(1, 3, 2),
        new Linear(3, 2, center: 0),
        new Rbf(1, 2) + new Matern32(0.8, 1.3) * new Periodic(1, 3, 2)
    ];

    [Theory]
    [MemberData(nameof(OneInputKernels))]
    public void Covariance_WhenPointsHaveOneInput_MatchesNumbers(Kernel kernel)
    {
        var gradient = new double[kernel.SettingCount];

        kernel.WriteGradient([0.3], [1.1], gradient);

        Assert.Equal(kernel.Covariance(0.3, 1.1), kernel.Covariance([0.3], [1.1]));
        Assert.Equal(kernel.Gradient(0.3, 1.1).AsSpan().ToArray(), gradient);
    }

    [Theory]
    [MemberData(nameof(OneInputKernels))]
    public void Covariance_WhenOneInputKernelIsGivenAnotherCount_ThrowsArgumentException(Kernel kernel)
    {
        var gradient = new double[kernel.SettingCount];

        Assert.Throws<ArgumentException>(() => kernel.Covariance([], []));
        Assert.Throws<ArgumentException>(() => kernel.Covariance([1, 2], [1, 2]));
        Assert.Throws<ArgumentException>(() => kernel.Covariance([1], [1, 2]));
        Assert.Throws<ArgumentException>(() => kernel.Covariance([1, 2], [1]));
        Assert.Throws<ArgumentException>(() => kernel.WriteGradient([1, 2], [1, 2], gradient));
    }

    [Fact]
    public void InputCount_WhenOneSideReadsAnyNumber_IsThatOfTheOther()
    {
        var two = new Rbf([1, 1], 2);
        var any = new Periodic(1, 3, 2).On(0);

        Assert.Equal(2, (two + any).InputCount);
        Assert.Equal(2, (any * two).InputCount);
        Assert.Null((any + any).InputCount);
    }

    [Fact]
    public void Covariance_WhenInputCountIsWrongInsideASum_NamesTheKernelThatCannotTakeIt()
    {
        var kernel = new Rbf(1, 2) + new Periodic(1, 3, 2);

        var exception = Assert.Throws<ArgumentException>(() => kernel.Covariance([1, 2], [3, 4]));

        Assert.StartsWith("The number of inputs for Rbf is 1, but the points have 2. ", exception.Message);
    }
}
