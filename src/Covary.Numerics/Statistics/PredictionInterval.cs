namespace Covary.Numerics.Statistics;

/// <summary>
/// The range where the next observation falls with a given probability. A <see cref="ConfidenceInterval"/> is for a
/// fixed value, such as the mean. It becomes narrow with enough data, and this does not, because single observations
/// still vary.
/// </summary>
/// <param name="Lower">The lower end.</param>
/// <param name="Upper">The upper end.</param>
/// <param name="Probability">
/// How often the method works: 0.95 means that if we drew many samples, and one more observation after each, about 95%
/// of these extra ones would fall in the interval made from their own sample.
/// </param>
public readonly record struct PredictionInterval(double Lower, double Upper, double Probability);
