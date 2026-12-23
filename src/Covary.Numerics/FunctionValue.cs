namespace Covary.Numerics;

internal static class FunctionValue
{
    extension(Func<double, double> f)
    {
        /// <summary>f(x), or an error that names x if f has no finite value there. The hint ends its message.</summary>
        public double FiniteValueAt(double x, string hint = "")
        {
            var value = f(x);
            if (!double.IsFinite(value))
                throw new CalculationException($"f({x}) is {value}, but must be finite{hint}");

            return value;
        }
    }
}
