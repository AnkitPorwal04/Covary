namespace Covary.Plots.Layout;

/// <summary>The ordinary axis, where the position of a value is the value itself.</summary>
internal sealed class LinearScale : AxisScale
{
    public override string Allowed => $"between {-AxisRange.LargestValue} and {AxisRange.LargestValue}";

    public override bool CanHold(double value) => AxisRange.CanHold(value);

    public override double Position(double value) => value;

    // from * (1 - t) + to * t
    public override double Between(double from, double to, double t) => double.Lerp(from, to, t);

    public override AxisRange Covering(IReadOnlyCollection<double> values) => AxisRange.Covering(values);

    public override Tick[] Ticks(AxisRange positions) => TickGenerator.Between(positions);
}
