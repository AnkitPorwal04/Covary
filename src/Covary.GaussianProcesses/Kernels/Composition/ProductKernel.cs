namespace Covary.GaussianProcesses.Kernels.Composition;

internal sealed class ProductKernel(Kernel left, Kernel right) : BinaryKernel(left, right)
{
    public override double Covariance(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2)
    {
        // covariances simply multiply k(x1,x2) = k1(x1,x2)*k2(x1,x2)
        return Left.Covariance(x1, x2) * Right.Covariance(x1, x2);
    }

    public override void WriteGradient(ReadOnlySpan<double> x1, ReadOnlySpan<double> x2, Span<double> destination)
    {
        CheckLength(destination);

        // gradient requires product rule:
        // delta k = [k_r * delta k_l , k_l * delta k_r]^T
        // so [cov_r * grad_l, cov_l * grad_r]
        var split = Left.SettingCount;
        var leftGradient = destination[..split];
        var rightGradient = destination[split..];

        Left.WriteGradient(x1, x2, leftGradient);
        Right.WriteGradient(x1, x2, rightGradient);

        var leftCovariance = Left.Covariance(x1, x2);
        var rightCovariance = Right.Covariance(x1, x2);

        for (var i = 0; i < leftGradient.Length; i++)
        {
            leftGradient[i] *= rightCovariance;
        }

        for (var i = 0; i < rightGradient.Length; i++)
        {
            rightGradient[i] *= leftCovariance;
        }
    }

    protected override Kernel Rebuild(Kernel newLeft, Kernel newRight) => new ProductKernel(newLeft, newRight);
}
