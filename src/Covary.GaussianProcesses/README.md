# Covary.GaussianProcesses

Gaussian process regression for .NET 10. Fit a curve through noisy observations, and see how sure the model is at each point.

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Optimization;
using Covary.Numerics.Statistics;

double[] x = [0, 1, 2, 3, 4, 5, 6, 7];
double[] y = [0.1, 0.9, 0.8, 0.2, -0.8, -0.9, -0.2, 0.7];

// a guess at the settings (hyperparameters)
var model = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.01);
var guess = model.Fit(x, y).Predict(2.5);
Console.WriteLine($"{guess.Mean:F2} +- {guess.StandardDeviation:F2}");       // 0.56 +- 0.12

// training searches for settings that suit the observations better, and keeps the best of several starts
// take the starts from the scale of the data, and the same lines work in any units
var range = x.Max() - x.Min();
var variance = y.SampleVariance();
var mean = new ConstantMean(y.Mean());
GaussianProcess Start(double lengthScale) => new(new Rbf(lengthScale, variance), noiseVariance: variance / 10, mean);

var trainer = new GaussianProcessTrainer(new Bfgs<double>(tolerance: 1e-5, maxIterations: 100));
var result = trainer.Train(x, y, Start(range / 50), Start(range / 10), Start(range / 2));
var trained = result.Posterior.Predict(2.5);
Console.WriteLine($"{trained.Mean:F2} +- {trained.StandardDeviation:F2}");   // 0.57 +- 0.08
```

Draw the curve in a band with [Covary.Plots](https://github.com/covary-dotnet/Covary/tree/main/src/Covary.Plots), a package of its own. The band takes the settings as known, so after training on few observations it is too narrow: in simulations, a 95% band held the curve 60% to 85% of the time with 12 observations, 90% with 25 and 93% with 100. It is narrow near the observations, and wide where there are none:

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Plots;

double[] x = [0, 1, 2, 3, 6, 7];
double[] y = [0.1, 0.9, 0.8, 0.2, -0.2, 0.7];
var curve = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.01).Fit(x, y);

double[] at = [.. Enumerable.Range(0, 161).Select(i => i / 20.0)];
var predictions = at.Select(t => curve.Predict(t)).ToArray();
double[] lower = [.. predictions.Select(p => p.Mean - 1.96 * p.StandardDeviation)];
double[] upper = [.. predictions.Select(p => p.Mean + 1.96 * p.StandardDeviation)];

var plot = new Plot { Title = "A curve through six observations" };
plot.FillBetween(at, lower, upper, label: "95% interval");
plot.Function(t => curve.Predict(t).Mean, 0, 8, label: "Curve");
plot.Scatter(x, y, label: "Observations");

File.WriteAllText("curve.svg", plot.ToSvg());
```

- `Predict` is for the curve itself. `PredictObservation` is for a new observation, so it adds the noise.
- `PredictLeaveOneOut` predicts each observation from all the others, to show how large the errors are and which one looks wrong. With few observations, a trained model looks clearly better there than on new data.
- One wrong observation pulls the whole curve. Look for one that is more than 3 deviations from its prediction in `PredictLeaveOneOut`, find out what happened there, leave it out and train again. If a fifth of them are wrong, this does not find them.
- Settings are in the units of the data. With x in thousands and a length scale of 1, every observation looks unrelated to the others, and training can stay there and still say that it converged. Add a start with the typical gap between neighbours if the curve has more than about 30 waves, or if the x are in narrow clusters or one is far away.
- The prior mean is 0 unless you give another, so take the average away from y first, or pass a `ConstantMean`. Beyond the observations the curve goes back to that mean, so for a forecast of something that grows or falls, add a `Linear` kernel, as in the last example.
- The kernels, in `Covary.GaussianProcesses.Kernels`, are `Rbf`, `Matern12`, `Matern32`, `Matern52`, `RationalQuadratic`, `Periodic` and `Linear`, and `+` and `*` combine them.
- `Fit` takes an array, a `Vector`, a slice such as `values[..10]`, or `[1, 2, 3]`. With a `List<double>`, write `[.. values]`.
- A kernel or a mean of your own derives from `Kernel` or `IMeanFunction`, and reads the inputs of a point as `x[0]`, `x[1]` and so on. If it reads more than one, it says so in `InputCount`.

If some observations are surer than others, pass the standard error of each, in the units of y. `Train` takes them in the same place:

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;

// a good instrument, and a poor one with ten times the error
double[] hours = [0, 1, 2, 3, 4, 5, 6, 7];
double[] level = [0.03, 0.87, 0.45, 0.14, -0.72, -1.60, -0.31, 0.20];
double[] errors = [0.05, 0.05, 0.5, 0.05, 0.05, 0.5, 0.05, 0.5];

// a noise variance of 0, because the errors are all the noise there is
var curve = new GaussianProcess(new Rbf(lengthScale: 1.5, variance: 1), noiseVariance: 0).Fit(hours, level, errors);
var atFive = curve.Predict(5);
Console.WriteLine($"{atFive.Mean:F2} +- {atFive.StandardDeviation:F2}");     // -0.90 +- 0.16

// a new reading of the good instrument
var reading = curve.PredictObservation(5, standardError: 0.05);
Console.WriteLine($"{reading.Mean:F2} +- {reading.StandardDeviation:F2}");   // -0.90 +- 0.17
```

For several inputs, pass a table with a row for each observation, and give the kernel a length scale for each input, in its own units. `On` puts a kernel on some of the inputs, counted from 0:

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.LinearAlgebra;

// degrees at some hours of the day, and heights in metres
double[] hour = [2, 8, 14, 20, 5, 11, 17, 23];
double[] height = [0, 0, 0, 0, 900, 900, 900, 900];
double[] degrees = [9.0, 11.6, 19.1, 16.4, 2.9, 9.6, 13.1, 6.4];
var x = Matrix<double>.FromColumns(hour, height);

// 6 hours or 1000 metres make about the same difference
var model = new GaussianProcess(new Rbf([6, 1000], variance: 25), noiseVariance: 0.1, new ConstantMean(11));
Console.WriteLine($"{model.Fit(x, degrees).Predict([14, 900]).Mean:F1}");      // 13.0

// or a daily cycle, plus a trend with height: a line with a slope of about 0.01 degrees a metre, up or down,
// around the average height, 450
var daily = new Periodic(lengthScale: 1, period: 24, variance: 25).On(0);
var trend = new Linear(slopeVariance: 0.01 * 0.01, interceptVariance: 25, center: 450).On(1);
var both = new GaussianProcess(daily + trend, noiseVariance: 0.1, new ConstantMean(11)).Fit(x, degrees);

// 2000 metres is far above the highest observation, and the line goes on down. An Rbf in place of Linear would turn
// back towards the average, and give 12.4
Console.WriteLine($"{both.Predict([14, 2000]).Mean:F1}");                      // 5.7
```

There is a [longer example with its picture](https://github.com/covary-dotnet/Covary) on the front page of Covary.
