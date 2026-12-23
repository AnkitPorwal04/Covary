# Covary.Numerics

Fractions, prime numbers, algebra, calculus, special functions, interpolation, vectors, matrices, Fourier transforms, statistics, regression, distributions and optimisation for .NET 10. The [code](https://github.com/covary-dotnet/Covary/tree/main/src/Covary.Numerics) is written to be read, so each method shows the mathematics it uses.

If you know Math.NET, NumPy or SciPy, start with [the same lines side by side](https://github.com/covary-dotnet/Covary/blob/main/src/Covary.Numerics/ComingFrom.md), and what differs without an error.

```csharp
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Statistics;

double[] heights = [150, 160, 170, 180];
Console.WriteLine(heights.Mean());                         // 165

var twoCoins = new Binomial(trials: 2, successProbability: 0.5);
Console.WriteLine($"{twoCoins.Probability(1):F2}");        // 0.50

// 2x +  y = 5
//  x + 3y = 10
var a = Matrix<double>.From([[2, 1], [1, 3]]);
var x = Lu<double>.Factorize(a).Solve([5, 10]);
Console.WriteLine(x);                                      // [1, 3]
```

Most methods take an array, a `Vector`, a slice such as `values[..10]`, or `[1, 2, 3]`. With a `List<double>`, write `[.. values]`. For LINQ on a `Vector`, or a statistic such as `Mean()`, write `v.ToArray()`. `Matrix<double>.FromColumns(areas, ages)` makes a table from arrays, with a row for each house.

Each subject has its own namespace:

| `Covary.Numerics.` | What is in it |
| --- | --- |
| `Statistics` | averages, intervals, sample size and tests. Start at `SampleStatistics` and `HypothesisTest` |
| `Regression` | lines and curves through data, a yes or no (`LogisticRegression`), counts (`PoissonRegression`), readings in groups, such as pupils in schools (`MixedEffectsRegression`), and a line whose slopes you know something about (`BayesianLinearRegression`). Start at `LinearRegression` |
| `Distributions` | densities, probabilities, quantiles and random draws. `LogDensity` of the usual priors also takes a `Dual`, for a gradient. Start at `Normal` and `Binomial` |
| `Sampling` | random numbers that never change for a seed (`PhiloxRandom`), points that fill a range evenly (`HaltonSequence`), and draws from a density that is only a formula, such as the posterior of a Bayesian model (MCMC, `Metropolis`, or `Nuts` for many unknowns) |
| `Calculus` | derivatives, integrals, differential equations and automatic differentiation (`Gradient`). Start at `Derivative` and `Integral` |
| `Optimization` | the lowest point of a function, also with limits. Start at `NelderMead`, or at `LinearProgram` and `QuadraticProgram` for sums and squares |
| `LinearAlgebra` | vectors, matrices, simultaneous equations and eigenvalues. Start at `Matrix`, `Lu` and `Svd` |
| `Algebra` | where a function is 0, or several at once (`Root`), and polynomials with their roots (`Polynomial`) |
| `Interpolation` | a curve through points, or a surface through a grid or scattered points. Start at `CubicSpline` |
| `Signals` | Fourier transforms, for the waves in a signal or an image (`FourierTransform`, `Spectrum`), smoothing (`Convolution`), low and high pass (`Filter`) and delays (`CrossCorrelation`) |
| `TimeSeries` | a forecast with a season, such as monthly sales (`ExponentialSmoothing`), and what moves while you read it, such as the position of a car (`KalmanFilter`, and `KalmanSmoother` once all readings are in) |
| `Arithmetic` | exact fractions (`Fraction`), and primes, divisors and combinations (`WholeNumbers`) |
| `SpecialFunctions` | the gamma, beta, error, Bessel, Airy and zeta functions, the exponential, logarithmic, sine, Fresnel, Dawson and elliptic integrals, the elliptic functions sn, cn and dn, and the polynomials of Legendre, Chebyshev, Hermite and Laguerre. Start at `GammaFunction` |

Some subjects are listed type by type at the end of this page.

Fit a line, and ask how far to trust it:

```csharp
using Covary.Numerics.Regression;

double[] hours = [1, 2, 3, 4, 5];
double[] marks = [52, 55, 61, 64, 68];

var fit = LinearRegression.Fit(hours, marks);
var slope = fit.ConfidenceIntervalForSlope(input: 0, confidence: 0.95);
var student = fit.PredictionIntervalAt(6, probability: 0.95);

Console.WriteLine($"{fit.Slopes[0]:F1} marks an hour");           // 4.1 marks an hour
Console.WriteLine($"+- {fit.StandardErrorOfSlope(0):F2}");        // +- 0.25
Console.WriteLine($"{slope.Lower:F1} to {slope.Upper:F1}");       // 3.3 to 4.9
Console.WriteLine($"{student.Lower:F1} to {student.Upper:F1}");   // 68.6 to 76.0
```

If you know something about a slope before you see the data, say it as a prior. Last year an hour was worth about 2 marks, give or take 1:

```csharp
using Covary.Numerics.Distributions;
using Covary.Numerics.Regression;

double[] hours = [1, 2, 3, 4, 5];
double[] marks = [52, 55, 61, 64, 68];

var fit = BayesianLinearRegression.Fit(hours, marks, slope: Normal.FromStandardDeviation(2, 1));
var slope = fit.Slope(0);

Console.WriteLine($"{slope.Quantile(0.025):F1} to {slope.Quantile(0.975):F1}");                     // 2.5 to 4.5
Console.WriteLine($"above 3 with {slope.ProbabilityAbove(3):F2}");                                  // above 3 with 0.94
Console.WriteLine($"above 70 with {fit.PredictObservation(6).ProbabilityAbove(70):F2}");            // above 70 with 0.83
```

If several readings come from the same person, plant or school, say which. A plain line takes them all as new evidence. `varyingSlopes: [0]` lets input 0 count more in one group than in another, and `[]` says that it counts the same in all:

```csharp
using Covary.Numerics.Regression;

// the height of six plants in cm, each measured in four weeks
double[] weeks = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
double[] height =
[
    5.1, 7.0, 9.2, 10.9, 6.0, 9.1, 11.8, 15.2, 4.2, 5.4, 7.1, 8.0,
    7.3, 9.4, 11.9, 13.8, 5.2, 8.1, 10.7, 14.1, 6.4, 7.9, 9.1, 10.8
];
string[] plants = [.. height.Select((_, i) => $"plant {i / 4 + 1}")];

var growth = MixedEffectsRegression.Fit(weeks, height, plants, varyingSlopes: [0]);
var week = growth.ConfidenceIntervalForSlope(input: 0, confidence: 0.95);
var next = growth.PredictionIntervalAt(5, "plant 2", probability: 0.95);
Console.WriteLine($"{growth.Slopes[0]:F1} cm a week, {week.Lower:F1} to {week.Upper:F1}");   // 2.1 cm a week, 1.3 to 3.0
Console.WriteLine($"plant 2 next week: {next.Lower:F1} to {next.Upper:F1}");               // plant 2 next week: 17.2 to 18.9
```

If some values are missing, skip those records first. The maths refuses a gap, and two lists that are skipped one by one no longer match:

```csharp
using Covary.Numerics.Regression;
using Covary.Numerics.Statistics;

(string Name, double? Hours, double? Marks)[] pupils =
    [("Ann", 1, 52), ("Ben", 2, null), ("Cat", 3, 61), ("Dan", null, 70), ("Eve", 4, 64), ("Fay", 5, 68)];

var (kept, skipped) = pupils.SkipMissing(pupil => pupil.Hours, pupil => pupil.Marks);
var fit = LinearRegression.Fit(
    [.. kept.Select(pupil => pupil.Hours!.Value)], [.. kept.Select(pupil => pupil.Marks!.Value)]);

Console.WriteLine(string.Join(", ", skipped.Select(pupil => pupil.Name)));   // Ben, Dan
Console.WriteLine($"{fit.Slopes[0]:F1} marks an hour");                      // 4.0 marks an hour
```

To put answers back beside records without a name, `pupils.Index().SkipMissing(pupil => pupil.Item.Hours)` keeps the place of each.

Fit any other curve, written with `Dual`, from a guess at its parameters. For a curve of no known form, see [Covary.GaussianProcesses](https://github.com/covary-dotnet/Covary/tree/main/src/Covary.GaussianProcesses):

```csharp
using Covary.Numerics.Calculus;
using Covary.Numerics.Regression;

double[] minutes = [0, 5, 10, 15, 20, 30];
double[] degrees = [90, 71, 57, 47, 40, 31];

// a cup of tea cools as a * exp(-b * x) + c, where c is the temperature of the room
var tea = NonlinearRegression.Fit(
    minutes, degrees, (x, p) => p[0] * Dual.Exp(-p[1] * x) + p[2], initial: [60, 0.1, 20]);
var room = tea.ConfidenceIntervalForParameter(2, confidence: 0.95);
Console.WriteLine($"{room.Lower:F1} to {room.Upper:F1} degrees");         // 20.5 to 22.2 degrees
```

Compare two groups with a t-test. Welch's does not assume that both vary equally:

```csharp
using Covary.Numerics.Statistics;

double[] control = [4.1, 5.0, 5.2, 5.6, 5.9, 6.3, 6.4, 7.2];
double[] treated = [5.8, 6.6, 7.0, 7.1, 7.5, 7.9, 8.3, 11.6];

var test = HypothesisTest.WelchT(treated, control);
Console.WriteLine($"t = {test.Statistic:F2}, p = {test.PValue:F3}");      // t = 2.86, p = 0.016

var more = ConfidenceInterval.ForDifferenceOfMeans(treated, control, confidence: 0.95);
Console.WriteLine($"{more.Lower:F1} to {more.Upper:F1} higher");          // 0.5 to 3.6 higher
```

Find a derivative or an integral, or solve a differential equation. `largestStep` is how far from x the function may be used:

```csharp
using Covary.Numerics.Calculus;

double Speed(double t) => 10 * (1 - Math.Exp(-t));
Console.WriteLine($"{Derivative.At(Speed, 2, largestStep: 0.5):F4}");     // 1.3534
Console.WriteLine($"{Integral.Between(Speed, 0, 2):F4}");                 // 11.3534

// half of 100 mg of a drug leaves the blood every 4 hours: y' = -log(2) / 4 * y, and y is 100 at time 0
var drug = DifferentialEquation.SolveAdaptively(
    (t, y) => -Math.Log(2) / 4 * y, initial: 100, range: (0, 12), tolerance: 1e-8);
Console.WriteLine($"{drug.Values[^1]:F2} mg after 12 hours");             // 12.50 mg after 12 hours
Console.WriteLine($"{drug.At(4):F2} mg after 4 hours");                   // 50.00 mg after 4 hours

// a ball thrown up at 10 m/s. y holds its height and its speed, and the path ends where it lands
var ball = DifferentialEquation.SolveAdaptively(
    (t, y) => [y[1], -9.81], [0, 10],
    range: (0, 60), tolerance: 1e-8, until: (t, y) => y[0] < 0);
Console.WriteLine($"It lands after {ball.Times[^1]:F2} s");               // It lands after 2.04 s
```

For the highest point of the ball, end the path with `until: (t, y) => y[1] < 0`, because `Values` holds only the steps. For a time in between, or a smooth plot, use `At`.

If a part of y settles far faster than the rest, as in a chemical reaction or heat in a rod, the equation is stiff, and `SolveAdaptively` runs out of steps: use `DifferentialEquation.SolveStiff`, which takes the same arguments.

If y is not known at the start, but has to meet conditions at both ends, as for a beam on two supports or a cable between two poles, use `DifferentialEquation.SolveBoundaryValues`. It takes the conditions and a first guess in place of `initial`.

Find the lowest point of a function. `NelderMead` needs only the function. So does `LimitedMemoryBfgs`, which can keep each input within limits. `Bfgs` is faster and suits more inputs, and takes a gradient, which `Gradient.At` works out for a function written with `Dual`:

```csharp
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

double Cost(Vector<double> p) => Math.Pow(p[0] - 3, 2) + 10 * Math.Pow(p[1] + 1, 2);
double[] start = [0, 0];

var search = new NelderMead<double>(initialStep: 0.5, tolerance: 1e-6, maxIterations: 1000);
var lowest = search.Minimize(Cost, start);
Console.WriteLine($"{lowest.Position[0]:F3}, {lowest.Position[1]:F3}");   // 3.000, -1.000
Console.WriteLine(lowest.Reason);                                         // Converged

// with neither below 0. There can be an upper limit too, or only that
var limited = new LimitedMemoryBfgs<double>(tolerance: 1e-5, maxIterations: 1000);
var within = limited.Minimize(Cost, start, lower: [0, 0]);
Console.WriteLine($"{within.Position[0]:F3}, {within.Position[1]:F3}");   // 3.000, 0.000

Dual DualCost(Vector<Dual> p) => (p[0] - 3) * (p[0] - 3) + 10 * (p[1] + 1) * (p[1] + 1);

var bfgs = new Bfgs<double>(tolerance: 1e-5, maxIterations: 1000);
var same = bfgs.Minimize(p => Gradient.At(DualCost, p), start);
Console.WriteLine($"{same.Position[0]:F3}, {same.Position[1]:F3}");       // 3.000, -1.000
```

For many inputs, such as the weights of a model, use `Gradient.ByReverseMode`. It runs your function once and then goes back over it, which is backpropagation. Write it with whole vectors, and `Map` for what happens to each entry. The weights of a layer in a neural network are `p[..256].ToMatrix(8, 32)`, and a whole matrix is one step too. For a likelihood with a covariance, there is `Cholesky()`:

```csharp
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

// a line through six readings, where the fifth went wrong
var x = Matrix<double>.From([[1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6]]);
Vector<double> y = [3.1, 4.9, 7.0, 9.2, 20.0, 12.9];

// a large error counts for its logarithm, and not for its square, so it cannot pull the line far
Variable Loss(VariableVector line)
{
    var errors = y - x * line;
    return errors.Map(error => Dual.Log(1 + error * error)).Sum();
}

var search = new Bfgs<double>(tolerance: 1e-6, maxIterations: 200);
var line = search.Minimize(p => Gradient.ByReverseMode(Loss, p), [0, 0]).Position;
Console.WriteLine($"{line[0]:F2} + {line[1]:F2} * x");                    // 1.05 + 2.00 * x
```

Least squares gives a slope of 2.76 there, where the other five points lie along 2.

All of these stop at the bottom of the nearest valley. If there are several, `DifferentialEvolution` searches a whole box. It can still miss the lowest, so run it a few times and keep the best:

```csharp
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;

// a valley near every pair of whole numbers, and the lowest is at (1, 2)
double Valley(double d) => d * d - 5 * Math.Cos(2 * Math.PI * d);
double Cost(Vector<double> p) => Valley(p[0] - 1) + Valley(p[1] - 2);

var nearest = new LimitedMemoryBfgs<double>(tolerance: 1e-5, maxIterations: 1000).Minimize(Cost, [4, 4]);
Console.WriteLine($"{nearest.Position[0]:F2}, {nearest.Position[1]:F2}"); // 3.97, 3.98

var search = new DifferentialEvolution(tolerance: 1e-6, maxIterations: 1000);
var random = new Random(1);
var tries = Enumerable.Range(0, 3).Select(_ => search.Minimize(Cost, lower: [-5, -5], upper: [5, 5], random));
var best = tries.MinBy(result => result.Value)!;
Console.WriteLine($"{best.Position[0]:F2}, {best.Position[1]:F2}");       // 1.00, 2.00
```

Forecast monthly sales, with their season. `Fit` finds out by itself how fast things change, and whether there is a trend. The values have to be at equal steps, without a gap:

```csharp
using Covary.Numerics.TimeSeries;

double[] sales =
[
    112, 118, 135, 148, 171, 196, 214, 209, 168, 142, 121, 158,
    121, 124, 149, 155, 186, 205, 231, 222, 177, 155, 127, 171,
    128, 137, 153, 170, 192, 221, 240, 236, 189, 160, 139, 180
];

var forecast = ExponentialSmoothing.Fit(sales, period: 12);
var july = forecast.PredictionIntervalAt(7, probability: 0.95);
var year = forecast.PredictionIntervalForSum(12, probability: 0.95);

Console.WriteLine($"{forecast.Predict(7):F0} in July");                   // 250 in July
Console.WriteLine($"{july.Lower:F0} to {july.Upper:F0}");                 // 243 to 257
Console.WriteLine($"{year.Lower:F0} to {year.Upper:F0} in the year");     // 2242 to 2311 in the year
```

If July is 20% above the average, and not 40 sales, the season grows with the sales: fit `Math.Log` of them, and take `Math.Exp` of the forecast and of both ends.

For a line through values in time, check the residuals with `LjungBox`. If each error keeps part of the one before, and so does x, the interval of the slope is far too narrow. With the y and x of the point before as inputs too, it is right again. Here nothing links x and y, so the slope is 0:

```csharp
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Regression;
using Covary.Numerics.Sampling;
using Covary.Numerics.Statistics;

var random = new PhiloxRandom(seed: 1);
var step = Normal.FromStandardDeviation(0, 1);
var (x, y) = (new double[100], new double[100]);
for (var t = 1; t < 100; t++)
    (x[t], y[t]) = (x[t - 1] + step.Sample(random), y[t - 1] + step.Sample(random));

var line = LinearRegression.Fit(x, y);
var wrong = line.ConfidenceIntervalForSlope(input: 0, confidence: 0.95);
Console.WriteLine($"{wrong.Lower:F2} to {wrong.Upper:F2}");                             // 0.38 to 0.62
Console.WriteLine(HypothesisTest.LjungBox(line.Residuals, lags: 10).PValue < 0.001);   // True

// the first point has none before it, so it is left out
var inputs = Matrix<double>.FromColumns(x[1..], x[..^1], y[..^1]);
var right = LinearRegression.Fit(inputs, y[1..]).ConfidenceIntervalForSlope(input: 0, confidence: 0.95);
Console.WriteLine($"{right.Lower:F2} to {right.Upper:F2}");                             // -0.26 to 0.08
```

Slope 0 still says how much y changes with the x of the same moment. Test the residuals again, and if they are still related, add earlier points too, such as 12 months before. This is no cure if x is time itself or a month: the one before adds nothing new, and `Fit` throws.

Follow something as readings come in, also with gaps between them. Here a car is somewhere within about 10 m of the start, its speed is unknown, and each position is off by about 1 m:

```csharp
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.TimeSeries;

(double Seconds, double Metres)[] fixes = [(0, 0.4), (1, 9.1), (2, 21.3), (3, 29.2), (8, 80.9), (9, 89.6)];

// the state is the position and the speed, with variances of 10^2 and 20^2
var car = new KalmanFilter([0, 0], Matrix<double>.From([[100, 0], [0, 400]]));
var time = 0.0;
foreach (var (seconds, metres) in fixes)
{
    var dt = seconds - time;
    time = seconds;

    // position + dt * speed, and a speed that changes at random, by a variance of 0.5 each second
    var push = 0.5 * Matrix<double>.From([[dt * dt * dt / 3, dt * dt / 2], [dt * dt / 2, dt]]);
    car.Predict(transition: Matrix<double>.From([[1, dt], [0, 1]]), noise: push);
    car.Update([metres], observation: Matrix<double>.From([[1, 0]]), noise: Matrix<double>.From([[1]]));
}

Console.WriteLine($"{car.Mean[0]:F1} m, +- {Math.Sqrt(car.Covariance[0, 0]):F1}");         // 90.0 m, +- 0.8
Console.WriteLine($"{car.Mean[1]:F1} m/s, +- {Math.Sqrt(car.Covariance[1, 1]):F1}");       // 9.7 m/s, +- 0.9
```

For one number, such as the temperature of a room, every matrix is 1 by 1: `new KalmanFilter([18], Matrix<double>.From([[4]]))` expects 18 degrees, give or take 2.

The filter knows only the readings so far. Once all are in, `KalmanSmoother` finds where the car was at each step, also from what came later. It takes the same calls, so write `new KalmanSmoother` in the program above. Then `car.Smooth()` has a mean and a covariance for the start and for the state after each `Predict`: at the second fix, which read 9.1 m, the car was at 10.0 m, +- 0.6.

If you know the rates of a system, the matrix exponential gives its transition. Here drag also takes a fifth of the speed each second:

```csharp
using Covary.Numerics.LinearAlgebra;

// position' = speed, and speed' = -0.2 * speed
var rates = Matrix<double>.From([[0, 1], [0, -0.2]]);
var transition = (rates * 5).Exponential();
Console.WriteLine(transition * Vector<double>.From([0, 10]));   // [31.606, 3.67879]
```

After 5 seconds, a car that began at 10 m/s has gone 31.6 m and still does 3.7 m/s. In `car.Predict`, use `(rates * dt).Exponential()`.

If a rule is not linear, such as a distance, pass a function written with `Dual` in place of its matrix. This is the extended Kalman filter, and it is only approximate:

```csharp
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.TimeSeries;

// how far a phone is from a mast at (0, 0) and from one at (100, 0), each off by about 5 m
Vector<Dual> Distances(Vector<Dual> s) =>
    [Dual.Sqrt(s[0] * s[0] + s[1] * s[1]), Dual.Sqrt((s[0] - 100) * (s[0] - 100) + s[1] * s[1])];

var phone = new KalmanFilter([50, 50], 400 * Matrix<double>.Identity(2));
foreach (var reading in new[] { new[] { 39.0, 84.0 }, [33.0, 88.0], [38.0, 83.0] })
{
    phone.Update(reading, Distances, noise: 25 * Matrix<double>.Identity(2));
}

Console.WriteLine($"({phone.Mean[0]:F0}, {phone.Mean[1]:F0})");           // (20, 33)
Console.WriteLine($"{phone.NormalizedInnovationSquared:F1}");             // 0.8
```

`NormalizedInnovationSquared` says how far the last reading was from what was expected. It is usually near the number of values in the reading, here 2. From a start that is far off, the filter can lose the track and still be sure of itself. The number is then often far higher, but not always.
Two products bring in 3 and 5 each, and three machines have 4, 12 and 18 hours. `LinearProgram` finds what to make, and what one more hour is worth:

```csharp
using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

var plan = LinearProgram.Maximize([3, 5], [AtMost([1, 0], 4), AtMost([0, 2], 12), AtMost([3, 2], 18)], lower: [0, 0]);
Console.WriteLine($"{plan.Position[0]:F1} and {plan.Position[1]:F1}, for {plan.Value:F1}");   // 2.0 and 6.0, for 36.0
Console.WriteLine($"{plan.ShadowPrices[1]:F1} for an hour more on the second machine");       // 1.5 for an hour more on the second machine
```

If only whole numbers make sense, use `IntegerProgram`. A large van takes 9 parcels for 100, and a small one takes 4 for 50. What is the cheapest way to send 22?

```csharp
using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

var vans = IntegerProgram.Minimize([100, 50], [AtLeast([9, 4], 22)], lower: [0, 0]);
Console.WriteLine($"{vans.Position[0]} large and {vans.Position[1]} small, for {vans.Value}");   // 2 large and 1 small, for 250
```

Four shares, with the covariance of their returns over a year. `QuadraticProgram` finds the shares of a portfolio with the least risk that still returns 7%:

```csharp
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Optimization;
using static Covary.Numerics.Optimization.LinearConstraint;

var covariance = 0.0001 * Matrix<double>.From([
    [400, 60, 20, 0], [60, 225, 40, 10], [20, 40, 100, 5], [0, 10, 5, 25]]);

// the value is x . hessian . x / 2, so twice the covariance gives the variance
var portfolio = QuadraticProgram.Minimize(
    hessian: 2 * covariance,
    costs: [0, 0, 0, 0],
    [Exactly([1, 1, 1, 1], 1), AtLeast([0.12, 0.08, 0.06, 0.03], 0.07)],
    lower: [0, 0, 0, 0]);
Console.WriteLine(string.Join(", ", portfolio.Position.ToArray().Select(share => $"{share:F2}")));  // 0.24, 0.17, 0.32, 0.27
Console.WriteLine($"+- {Math.Sqrt(portfolio.Value):F3}");                                          // +- 0.075
```

For a large matrix that is mostly 0, store only the other entries. This one has 90,000 rows, and would take 65 GB as a `Matrix`. If a matrix is symmetric and positive definite, `ConjugateGradient` solves equations with it, and needs only a function that multiplies by it. For any other square matrix, `Gmres` takes the same arguments:

```csharp
using Covary.Numerics.LinearAlgebra;

// a hot plate of 300 by 300 points, where 4 * t - (its four neighbours) = heat, and the edge around it is kept at 0
const int side = 300;
var entries = new List<(int Row, int Column, double Value)>();
for (var i = 0; i < side * side; i++)
{
    entries.Add((i, i, 4));
    if (i % side > 0) entries.AddRange([(i, i - 1, -1), (i - 1, i, -1)]);      // the point to its left
    if (i >= side) entries.AddRange([(i, i - side, -1), (i - side, i, -1)]);   // the point above it
}

var plate = SparseMatrix<double>.Create(side * side, side * side, entries);
var heat = Vector<double>.Create(side * side, _ => 0.01);

var solution = new ConjugateGradient<double>(tolerance: 1e-8, maxIterations: 2000).Solve(t => plate * t, heat);
var middle = solution.X[side / 2 * side + side / 2];
Console.WriteLine($"{middle:F1} degrees in the middle, after {solution.Iterations} steps");   // 66.7 degrees in the middle, after 550 steps
Console.WriteLine(solution.Converged);                                    // True

// or without steps, which pays for several right-hand sides, or if ConjugateGradient needs very many steps
var direct = SparseCholesky<double>.Factorize(plate).Solve(heat);
Console.WriteLine($"{direct[side / 2 * side + side / 2]:F1} degrees");    // 66.7 degrees
```

`SparseLu` has the same two calls for a matrix that is not symmetric, such as a circuit or a strong current, where `Gmres` often finds no answer.

Fit distributions to data, and compare them. `LogNormal`, `Weibull`, `Beta` and others have a `Fit` too. With as many parameters each, the one with the larger sum of `LogDensity`, its log-likelihood, suits the data better. With few values a small difference decides nothing: with 40 values from a gamma with a shape of 2, the Weibull wins 39% of the time.

```csharp
using Covary.Numerics.Distributions;

double[] minutes = [1, 2, 2, 3, 4, 5, 8, 13];
var gamma = Gamma.Fit(minutes);
var normal = Normal.Fit(minutes);
Console.WriteLine($"{minutes.Sum(gamma.LogDensity):F1}, {minutes.Sum(normal.LogDensity):F1}");   // -19.7, -21.9
Console.WriteLine($"95% wait up to {gamma.Quantile(0.95):F1}");           // 95% wait up to 11.5

double[] heights = Normal.FromStandardDeviation(170, 10).Sample(new Random(1), count: 1000);
```

To repeat a result later, or on another computer, use a `PhiloxRandom`. For the same seed its numbers never change, while those of `new Random(1)` may change with the version of .NET. Repeats that run side by side get a stream each:

```csharp
using Covary.Numerics.Sampling;

var random = new PhiloxRandom(seed: 1);
Console.WriteLine($"{random.NextDouble():F8} {random.NextDouble():F8}");   // 0.30356803 0.84870875

// the share of 1,000 draws that are below 0.1, a hundred times. A stream left out is stream 0, so start at 1
var shares = new double[100];
Parallel.For(0, 100, i =>
{
    var repeat = new PhiloxRandom(seed: 1, stream: i + 1);
    shares[i] = Enumerable.Range(0, 1000).Count(_ => repeat.NextDouble() < 0.1) / 1000.0;
});
Console.WriteLine($"{shares.Average():F4}");                              // 0.1011
```

What a distribution or a bootstrap makes of these numbers may still change with the version of Covary or .NET, and with the computer, nearly always only in the last digits. So for a paper, save the draws too.

With the `Random` of .NET, use one for all the repeats, and not `new Random(0)`, `new Random(1)` and so on. Seeds in a row give related numbers: the average of 100 first draws varies 3 times too little. If every repeat needs its own, use the streams above.

To test the fit, pass `Gamma.Fit` itself: `HypothesisTest.KolmogorovSmirnov(minutes, Gamma.Fit, new Random(1))`. With the fitted `gamma.CumulativeProbability` in its place, the p-value is far too large, because `gamma` was made to suit the same data. For a normal distribution, `ShapiroWilk` is the stronger test.

For Bayesian statistics, a `Beta` is the posterior of an unknown proportion, and two of its quantiles are a credible interval:

```csharp
using Covary.Numerics.Distributions;

// 7 heads and 3 tails, after a prior of Beta(1, 1), which says that every share of heads is equally likely
var share = new Beta(1 + 7, 1 + 3);
Console.WriteLine($"95% probability: {share.Quantile(0.025):F2} to {share.Quantile(0.975):F2}");   // 95% probability: 0.39 to 0.89
Console.WriteLine($"{share.ProbabilityAbove(0.5):F2} that heads are more likely");                 // 0.89 that heads are more likely
```

For a posterior without such a formula, or with several unknowns, `Metropolis` needs only the log of prior times likelihood. It throws if the draws are too few for an answer. An answer that it gives is still an estimate, and a peak that no chain found is missing from it:

```csharp
using Covary.Numerics.Distributions;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;

// five readings of a thermometer, where neither the temperature nor the size of its errors is known
double[] readings = [20.4, 19.8, 20.6, 20.0, 20.7];
double Temperature(Vector<double> p) => p[0];
double Error(Vector<double> p) => p[1];

// the prior knows nothing of the temperature, and is 1 / error for the error
double LogDensity(Vector<double> p) =>
    readings.Sum(Normal.FromStandardDeviation(Temperature(p), Error(p)).LogDensity) - Math.Log(Error(p));

// the chains start about initialSpread apart, as far as each guess may be off. The error must be above 0
var draws = Metropolis.Sample(
    LogDensity, initial: [20, 1], initialSpread: [1, 1], new Random(1), lower: [double.NegativeInfinity, 0]);
Console.WriteLine($"{draws.Quantile(Temperature, 0.025):F1} to {draws.Quantile(Temperature, 0.975):F1}");   // 19.8 to 20.8
Console.WriteLine($"{draws.Probability(p => Temperature(p) > 20.5 && Error(p) > 0.6):F2}");                 // 0.06
```

For about 10 unknowns or more, `Nuts` gets there with far fewer calls. It is the No-U-Turn Sampler, which PyMC and Stan use, and follows the gradient. A model with groups is what people use it for most:

```csharp
using Covary.Numerics.Calculus;
using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Sampling;

// how much coaching added to the marks in eight schools, and 1 / the standard error of each (Rubin, 1981)
Vector<double> added = [28, 8, -3, 7, -1, 1, 18, 12];
Vector<double> precision = [1 / 15.0, 1 / 10.0, 1 / 16.0, 1 / 11.0, 1 / 9.0, 1 / 11.0, 1 / 10.0, 1 / 18.0];

// p holds the mean of all schools, their spread, and how many spreads each school is from the mean
Variable LogDensity(VariableVector p)
{
    var (mean, spread, z) = (p[0], p[1], p[2..]);
    var errors = (added - (mean + spread * z)).PointwiseMultiply(precision);

    // the priors: neither the mean nor the spread is likely to be far above 20 marks, and z is standard normal
    var priors = (mean * mean + spread * spread) / 400 + z.Dot(z);
    return -(errors.Dot(errors) + priors) / 2;
}

double[] initial = [8, 10, 0, 0, 0, 0, 0, 0, 0, 0];
double[] initialSpread = [10, 5, 1, 1, 1, 1, 1, 1, 1, 1];

// the spread must be above 0. Without this limit a negative one fits as well, and nothing throws
double[] lower = [double.NegativeInfinity, 0, .. Enumerable.Repeat(double.NegativeInfinity, 8)];
var draws = Nuts.Sample(p => Gradient.ByReverseMode(LogDensity, p), initial, initialSpread, new Random(1), lower: lower);

double School(Vector<double> p, int i) => p[0] + p[1] * p[i + 2];
Console.WriteLine($"{draws.Mean(p => School(p, 0)):F0} in the first school");                            // 11 in the first school
Console.WriteLine($"{draws.Probability(p => School(p, 0) > School(p, 2)):F1} that it beats the third");  // 0.7 that it beats the third
```

With the true gain of each school as the unknown, and not z, the density bends too sharply for the steps of `Nuts` where the spread comes close to 0. They diverge, and the draws can miss that part, so asking for an answer throws, and says which unknown it is.

.NET has a `Vector<T>` of its own in `System.Numerics`. If a file uses both namespaces, say which one you mean: `using Vector = Covary.Numerics.LinearAlgebra.Vector<double>;`

Some subjects, type by type. In `Statistics`:

- The values that you have: `SampleStatistics`, `RunningStatistics` for a stream, `DensityEstimate`, `PrincipalComponents`
- How sure you can be: `ConfidenceInterval`, `PredictionInterval`, `Bootstrap`, and `SampleSize` for how many to measure
- How large a difference is, in standard deviations: `EffectSize`
- One value far from the others: `HypothesisTest.Grubbs`
- `HypothesisTest` for groups: `WelchT` for two, `WelchAnova` for several, `MannWhitney` and `KruskalWallis` by rank
- `HypothesisTest` for counts: `ChiSquaredIndependence`, `FisherExact` for a small 2 by 2 table, and `McNemar` for the same people asked twice
- `HypothesisTest` for a normal shape, `ShapiroWilk`, for readings in time, `LjungBox`, and for two series that rise together, `Kendall`
- Many tests at once: `MultipleTesting`
- Values for another method: `MissingValues` to skip records with gaps, `Inputs` for a design matrix from records, `Scaling`

In `Distributions`, where each of the first four groups is an `IContinuousDistribution`:

- Any number: `Normal`, `StudentT`, `Cauchy`, `Laplace`, `Logistic`
- From a lowest value up: `Exponential`, `Weibull`, `LogNormal`, `Pareto`, `Gamma`, also for an inverse gamma, `InverseGaussian`, `ChiSquared`, `FisherF`
- Within a range: `Uniform`, `Triangular`, `Beta`
- Extremes: `GeneralizedExtremeValue`, with Gumbel, for the highest of each year, and `GeneralizedPareto` for losses above a threshold
- Whole numbers: `Bernoulli`, `Categorical`, `Binomial`, `BetaBinomial`, `Geometric`, `NegativeBinomial`, `Hypergeometric`, `Poisson`, `DiscreteUniform`
- Several values at once: `MultivariateNormal`, `Multinomial`, `Dirichlet`, `Wishart`, `InverseWishart`

In `LinearAlgebra`:

- Rows and columns: `Vector`, `Matrix`, `SparseMatrix` for a large one that is mostly 0, and `BandedMatrix` for one that is 0 away from its diagonal
- Equations: `Lu`, also with complex numbers, `Cholesky` for a covariance, `PivotedCholesky` for a singular one, and `BandedLu` for a banded one
- Large systems of equations: `SparseCholesky` or `ConjugateGradient` for a sparse one that is symmetric and positive definite, `SparseLu` or `Gmres` for any other sparse one
- Least squares: `Qr`, `NonNegativeLeastSquares` if no answer may be below 0, and `PseudoInverse` for any matrix
- Eigenvalues and singular values: `Eigen`, `SymmetricEigen`, `HermitianEigen` for a complex matrix, `GeneralizedSymmetricEigen` for A * x = value * B * x, as in vibrations, `Svd`
- How a system moves whose rates are linear, such as x' = a * x: the matrix exponential, `(a * t).Exponential()`

In `TimeSeries`:

- A forecast from values at equal steps: `ExponentialSmoothing`
- Follow a state from readings at any time: `KalmanFilter`

In `Interpolation`:

- A curve through points: `LinearInterpolation`, `CubicSpline`, `MonotoneSpline`, which never overshoots, and `PolynomialInterpolation`
- A surface through a table with a row for each x and a column for each y: `BilinearInterpolation`, `BicubicSpline`
- A surface through values at scattered points, such as weather stations: `ThinPlateSpline`

In `Signals`:

- Which waves there are: `FourierTransform`, for a signal or an image, and its `Spectrum`, with a `Window`
- A signal or an image as a sum of cosines, to compress or smooth it without a jump at its ends: `CosineTransform`. If it is held at 0 there, `SineTransform`
- Smooth a signal: `SavitzkyGolay`, which keeps peaks and gives derivatives too, and `Convolution` for a moving average
- Keep the waves below or above a frequency: `Filter`, or `Butterworth`, also for a live signal
- The delay between two signals: `CrossCorrelation`
