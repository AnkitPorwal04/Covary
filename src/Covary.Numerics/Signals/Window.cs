namespace Covary.Numerics.Signals;

/// <summary>
/// A weight for each sample, for <see cref="FourierTransform.AmplitudeSpectrum"/>. A window that falls to 0 at both
/// ends hides that a wave does not fit a whole number of times, so the wave leaks less into other frequencies.
/// </summary>
public enum Window
{
    /// <summary>
    /// The same weight for every sample (rectangular). It is the best one if every wave fits a whole number of times.
    /// </summary>
    None,

    /// <summary>
    /// The usual choice, to see which frequencies there are. A wave shows up at 3 or 4 of them, and the highest
    /// amplitude is up to 15% too low. It leaks 0.00004 of its amplitude 20 frequencies away, where None leaks 0.016.
    /// </summary>
    Hann,

    /// <summary>
    /// To read off an amplitude: the highest one is within 0.2%. A wave shows up at about 9 frequencies, so two waves
    /// must be at least 6 apart.
    /// </summary>
    FlatTop
}
