namespace Covary.Numerics.SpecialFunctions;

/// <summary>
/// log(1 + x) and exp(x) - 1 with all their digits for a small x. As written, 1 + 1e-20 rounds to 1, and both give 0.
/// </summary>
internal static class SmallArguments
{
    /// <summary>log(1 + x), for x of at least -1.</summary>
    public static double LogOnePlus(double x)
    {
        // from a half on, 1 + x keeps enough digits
        if (Math.Abs(x) >= 0.5) return Math.Log(1 + x);

        // atanh(t) = log((1 + t) / (1 - t)) / 2, and t = x / (2 + x) makes that log(1 + x) / 2
        return 2 * Math.Atanh(x / (2 + x));
    }

    public static double ExpMinusOne(double x)
    {
        // from 1 on, exp(x) is far enough from 1
        if (Math.Abs(x) >= 1) return Math.Exp(x) - 1;

        // sinh(x / 2) = (exp(x / 2) - exp(-x / 2)) / 2, so 2 * exp(x / 2) * sinh(x / 2) = exp(x) - 1
        return 2 * Math.Exp(x / 2) * Math.Sinh(x / 2);
    }
}
