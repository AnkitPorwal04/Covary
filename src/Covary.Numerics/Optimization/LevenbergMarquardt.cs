using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Optimization;

/// <summary>
/// The Levenberg-Marquardt method for nonlinear least squares: it finds the parameters that bring a curve closest to
/// the values y.
/// </summary>
internal static class LevenbergMarquardt
{
    // the hardest of NIST's test problems takes about 800
    private const int MaximumSteps = 2000;

    /// <summary>
    /// The curve gives one value for each value in y. The Qr is that of its Jacobian at the parameters found.
    /// </summary>
    /// <exception cref="CalculationException">
    /// The curve is not finite at the initial parameters, the search does not converge, or the parameters cannot be
    /// told apart.
    /// </exception>
    public static (Vector<double> Parameters, Vector<double> Residuals, Qr<double> Jacobian) Fit(
        Func<Vector<Dual>, Vector<Dual>> curve, Vector<double> y, Vector<double> initial)
    {
        // Gauss-Newton: near the parameters p, the curve is close to linear in a step d, with J its Jacobian:
        // curve(p + d) = curve(p) + J * d, so the residuals r = y - curve(p) become r - J * d
        // the d that makes those smallest is linear least squares. Take that step, and repeat from there
        //
        // far from the answer the curve bends, and the step can go much too far. So Levenberg and Marquardt make
        // |r - J * d|^2 + damping * |D * d|^2 small instead, which is the same step for a damping of 0, and a short
        // one downhill for a large damping. Raise it when a step fails, and lower it when a step works
        var parameters = initial;
        var values = Jacobian.ValueAt(curve, parameters);
        CheckFiniteStart(values);
        var residuals = y - values;

        // D holds the length of each column of J, which is how far the curve moves for 1 unit of that parameter
        // this makes D * d the same in any units. The largest so far stops a parameter that loses its effect
        // from running away
        var largest = new Vector<double>(initial.Length);
        var damping = 0.01; // nearly the whole Gauss-Newton step at first. If that is too long, it grows

        for (var step = 0; step < MaximumSteps; step++)
        {
            var jacobian = Jacobian.At(curve, parameters);
            CheckFiniteDerivatives(jacobian, parameters);
            largest = Vector<double>.Create(largest.Length, j => Math.Max(largest[j], jacobian.Column(j).Norm));

            if (CloserCurve() is not { } next)
                return Finish(curve, y, parameters, residuals, jacobian, largest);

            (parameters, residuals) = next;

            // Transtrum and Sethna suggest these factors, 2 up and 3 down
            damping = Math.Max(damping / 3, Rounding.MachineEpsilon<double>());

            // raises the damping until a step brings the curve closer, or returns null if none does
            (Vector<double> Parameters, Vector<double> Residuals)? CloserCurve()
            {
                for (; ; damping *= 2)
                {
                    var d = DampedStep(jacobian, residuals, largest, damping);

                    // on paper, d lowers |r| by at most (r / |r|) . (J * d). If that is lost in the rounding of |r|,
                    // so is what a shorter step does. The ! also gives up when r is 0, and r / |r| is NaN
                    var promised = (residuals / residuals.Norm).Dot(jacobian * d);
                    if (!(promised > Rounding.MachineEpsilon<double>() * residuals.Norm)) return null;

                    var trial = parameters + d;
                    var trialResiduals = y - Jacobian.ValueAt(curve, trial);

                    // where the curve is linear, every step keeps at least half of its promise. Ask for a quarter, or
                    // the steps can jump from side to side of the answer. False for NaN, where the step was too long
                    if (trialResiduals.Norm < residuals.Norm - promised / 4) return (trial, trialResiduals);
                }
            }
        }

        throw NotConverged(parameters);
    }

    private static Vector<double> DampedStep(
        Matrix<double> jacobian, Vector<double> residuals, Vector<double> sizes, double damping)
    {
        // |r - J * d|^2 + |root(damping) * D * d|^2 is the squared length of one longer vector, so this is still
        // linear least squares, with a row more for each parameter:
        // [        J         ] * d = [ r ]
        // [ root(damping) * D]       [ 0 ]
        var (points, parameters) = (jacobian.Rows, jacobian.Columns);
        var root = Math.Sqrt(damping);

        // a parameter without any effect has a size of 0. Any other number keeps it where it is
        double Damping(int j) => root * (sizes[j] == 0 ? 1 : sizes[j]);

        var rows = Matrix<double>.Create(
            points + parameters,
            parameters,
            (i, j) => i < points ? jacobian[i, j] : i - points == j ? Damping(j) : 0);
        var target = Vector<double>.Concat(residuals, new Vector<double>(parameters));

        return Qr<double>.Factorize(rows).SolveClosest(target);
    }

    /// <summary>
    /// Takes one last step if it helps, after checking that |r| is flat, and that no other parameters nearby give the
    /// same curve, to within rounding. A maximum is flat too, so a start exactly on one stays there.
    /// </summary>
    private static (Vector<double> Parameters, Vector<double> Residuals, Qr<double> Jacobian) Finish(
        Func<Vector<Dual>, Vector<Dual>> curve,
        Vector<double> y,
        Vector<double> parameters,
        Vector<double> residuals,
        Matrix<double> jacobian,
        Vector<double> largest)
    {
        // a * b * x is the same curve for a = 2, b = 3 and for a = 3, b = 2. The columns b * x and a * x of J are
        // then multiples of each other
        var qr = Qr<double>.TryFactorize(jacobian, out var dependent) ?? throw NotDistinct(dependent, parameters);

        // Qr looks at the direction of a column and not at its length. In a * exp(-b * x) with a = 0, b does nothing,
        // but a is 1e-17 after rounding. So compare the length of its column with the largest it has been, and take
        // 1e-14 of that for rounding, about 50 times the error of one sum
        for (var j = 0; j < largest.Length; j++)
        {
            if (jacobian.Column(j).Norm <= 1e-14 * largest[j])
                throw NotDistinct(j, parameters);
        }

        // the curve is rounded to about 2e-16 of |y| or |r|. Both can be small where its terms are not, as in
        // (x - a)^2 + (y - b)^2 - c^2 = 0 for a circle. Rounding a parameter p_j moves the curve by up to
        // 2e-16 * |p_j| * |column j of J|
        var ofValues = Rounding.MachineEpsilon<double>() * Math.Max(y.Norm, residuals.Norm);
        var ofParameters = Rounding.MachineEpsilon<double>() * Enumerable.Range(0, parameters.Length)
            .Sum(j => Math.Abs(parameters[j]) * jacobian.Column(j).Norm);

        // the Gauss-Newton step d would still lower |r| by about |J * d|^2 / (2 * |r|). At a minimum that is lost in
        // the rounding. Allow 1000 times that of the values, as a curve can round many times, and 10 times the other
        var step = qr.SolveClosest(residuals);
        var rounding = 1000 * ofValues + 10 * ofParameters;
        if ((jacobian * step).SquaredNorm > rounding * residuals.Norm) throw NotConverged(parameters);

        CheckSettled(curve, parameters, jacobian, ofValues + ofParameters);

        // |r| is flat at its minimum, so it only shows half of the digits of the parameters. This step finds the rest
        var answer = parameters + step;
        var answerResiduals = y - Jacobian.ValueAt(curve, answer);
        if (answerResiduals.Norm <= residuals.Norm + rounding)
        {
            // exp(-b) comes closer and closer to 0 as b grows. Each step adds 1 to b, and makes its column e times
            // shorter. Near an answer the last step hardly changes J, so refuse one that halves a column
            var last = Jacobian.At(curve, answer);
            for (var j = 0; j < parameters.Length; j++)
            {
                if (last.Column(j).Norm < jacobian.Column(j).Norm / 2) throw NotConverged(parameters);
            }

            return (answer, answerResiduals, qr);
        }

        // the step leaves out the second derivatives of the curve. They matter where the points are far from it, and
        // the step can then be too long and make the fit a little worse, so keep the parameters from before it
        // a hundredth of a standard error raises |r| by less than 1e-4 of itself. If it rises by more, rounding alone
        // moves the parameters far, so the points do not settle them. False for NaN, which is refused too
        if (answerResiduals.Norm <= residuals.Norm * (1 + 1e-4)) return (parameters, residuals, qr);

        throw NotConverged(parameters);
    }

    /// <summary>
    /// Refuses parameters that only rounding settles. In a * exp(-b * x) + 10000, an a of 1e-13 is lost when the sum
    /// is rounded, so b does nothing.
    /// </summary>
    private static void CheckSettled(
        Func<Vector<Dual>, Vector<Dual>> curve,
        Vector<double> parameters,
        Matrix<double> jacobian,
        double rounding)
    {
        // move each parameter up until the curve moves by one rounding. A column that changes by more than its own
        // length is only rounding too, and could just as well be 0. Then a move down changes it as well. If it does
        // not, the curve bends at one of the points, as in max(0, b - x) with b = 2 and a point at 2
        for (var j = 0; j < parameters.Length; j++)
        {
            var distance = rounding / jacobian.Column(j).Norm;
            var up = Change(j, distance);

            for (var k = 0; k < parameters.Length; k++)
            {
                var length = jacobian.Column(k).Norm;
                if (up.Column(k).Norm > length && Change(j, -distance).Column(k).Norm > length / 2)
                    throw NotDistinct(k, parameters);
            }
        }

        Matrix<double> Change(int parameter, double distance)
        {
            var moved = parameters[..];
            moved[parameter] += distance;

            return Jacobian.At(curve, moved) - jacobian;
        }
    }

    private static void CheckFiniteStart(Vector<double> values)
    {
        for (var i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i]))
                throw new CalculationException(
                    $"The curve is {values[i]} at point {i} with the initial parameters. Try others");
        }
    }

    private static void CheckFiniteDerivatives(Matrix<double> jacobian, Vector<double> parameters)
    {
        for (var i = 0; i < jacobian.Rows; i++)
        {
            for (var j = 0; j < jacobian.Columns; j++)
            {
                if (!double.IsFinite(jacobian[i, j]))
                    throw new CalculationException(
                        $"The derivative of the curve is {jacobian[i, j]} at point {i}, for parameter {j} near " +
                        $"{parameters}. Try other initial values");
            }
        }
    }

    private static CalculationException NotDistinct(int parameter, Vector<double> parameters) => new(
        $"Parameter {parameter} cannot be told apart from the others: near {parameters}, a change in it " +
        "does nothing to the curve that the others cannot do. Use fewer parameters, or other initial values");

    private static CalculationException NotConverged(Vector<double> parameters) => new(
        $"The fit did not converge, and stopped near {parameters}. Try initial values closer to the " +
        "answer, or fewer parameters");
}
