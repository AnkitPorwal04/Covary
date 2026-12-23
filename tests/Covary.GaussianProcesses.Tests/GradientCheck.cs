using Covary.Numerics.LinearAlgebra;

namespace Covary.GaussianProcesses.Tests;

internal static class GradientCheck
{
    // the error is about Nudge^2 because the function bends, plus 1e-16 / Nudge from rounding
    // they balance near 5e-6. This is a little smaller, because a periodic function bends quickly
    private const double Nudge = 3e-6;

    // rounding in a log marginal likelihood of about 20 leaves an error near 2e-9. Allow 5 times that
    private const double Tolerance = 1e-8;

    /// <summary>
    /// Checks every derivative against nudging that setting both ways:
    /// (value(settings + nudge) - value(settings - nudge)) / (2 * nudge).
    /// </summary>
    public static void MatchesNudges(
        Func<Vector<double>, double> value,
        Vector<double> settings,
        Vector<double> gradient)
    {
        Assert.Equal(settings.Length, gradient.Length);

        for (var i = 0; i < settings.Length; i++)
        {
            var nudge = new Vector<double>(settings.Length);
            nudge[i] = Nudge;

            var expected = (value(settings + nudge) - value(settings - nudge)) / (2 * Nudge);

            Assert.Equal(expected, gradient[i], Tolerance);
        }
    }
}
