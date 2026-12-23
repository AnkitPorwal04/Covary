# Covary

Covary is a maths library for C# and .NET 10: linear algebra, calculus, probability, statistics, regression and optimisation. It also fits curves to noisy readings with Gaussian processes, which say how uncertain the curve is, and draws charts of the result.

A gauge measured the tide every hour, but was off from 12:00 to 16:00. How high was the water in between?

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;
using Covary.Numerics.Optimization;
using Covary.Plots;

// the height of the tide each hour, in metres from its average. The gauge was off from 12:00 to 16:00
double[] hours = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 18, 19, 20, 21, 22, 23];
double[] heights =
[
    0.08, 0.84, 1.27, 1.54, 1.40, 0.83, 0.23, -0.75, -1.22, -1.56, -1.46, -0.94,
    1.08, 0.60, -0.29, -1.19, -1.41, -1.53, -1.19
];

// start from a guess at how quickly the tide turns and how noisy the gauge is, and let training improve it
var guess = new GaussianProcess(new Rbf(lengthScale: 2, variance: 1), noiseVariance: 0.01);
var trainer = new GaussianProcessTrainer(new Bfgs<double>(tolerance: 1e-5, maxIterations: 100));
var tide = trainer.Train(hours, heights, guess).Posterior;

// 95% of a normal distribution lies within 1.96 standard deviations of its mean
double Margin(double hour) => 1.96 * tide.Predict(hour).StandardDeviation;
Console.WriteLine($"Height at 14:00: {tide.Predict(14).Mean:F2} m, give or take {Margin(14):F2} m");

double[] times = [.. Enumerable.Range(0, 231).Select(i => i / 10.0)];
double[] lower = [.. times.Select(t => tide.Predict(t).Mean - Margin(t))];
double[] upper = [.. times.Select(t => tide.Predict(t).Mean + Margin(t))];

var plot = new Plot { Title = "Height of the tide", XLabel = "Hour", YLabel = "Metres" };
plot.FillBetween(times, lower, upper, label: "95% interval at each point", color: PlotColor.Blue);
plot.Function(t => tide.Predict(t).Mean, 0, 23, label: "Fitted curve", color: PlotColor.Blue);
plot.Scatter(hours, heights, label: "Readings", color: PlotColor.Rust);
File.WriteAllText("tide.svg", plot.ToSvg());
```

This prints `Height at 14:00: 0.91 m, give or take 0.60 m`, and draws:

![Readings of the tide and the fitted curve, in a band that is narrow near the readings and wide where they are missing](examples/Tide/tide.svg)

At each hour, the model gives a 95% chance that the height of the water is inside the band. That counts what training found, how quickly the tide turns and how noisy the gauge is, as exactly right. It never quite is, so the real chance is lower: in simulations, about 90% with readings like these, and 60% to 85% with only 12. The band leaves out the noise of the gauge, so a new reading can fall outside it more often. It is wide where there are no readings to go on.

The readings are made up: a wave that repeats every 12.4 hours, plus noise. The model expects values around 0, so take the average away from yours first.

## Packages

Each one has a page of its own, and you can take only what you need.

**[Covary.Numerics](src/Covary.Numerics)** has the mathematics on its own: fractions, prime numbers, roots, derivatives, integrals, differential equations, matrices, Fourier transforms, distributions, statistics, regression and optimisers. If you know Math.NET, NumPy or SciPy, see [what is called what](src/Covary.Numerics/ComingFrom.md).

```csharp
using Covary.Numerics.Arithmetic;
using Covary.Numerics.Calculus;

Console.WriteLine(new Fraction(1, 3) + new Fraction(1, 6));          // 1/2
Console.WriteLine($"{Integral.Between(Math.Sin, 0, Math.PI):F6}");   // 2.000000
```

**[Covary.GaussianProcesses](src/Covary.GaussianProcesses)** fits a curve through noisy readings when you also need to know how far to trust it. A kernel says how the curve can behave, such as smooth, rough or repeating.

```csharp
using Covary.GaussianProcesses;
using Covary.GaussianProcesses.Kernels;

var model = new GaussianProcess(new Rbf(lengthScale: 1, variance: 1), noiseVariance: 0.01);
var prediction = model.Fit([0, 1, 2], [0.1, 0.9, 1.1]).Predict(1.5);
Console.WriteLine($"{prediction.Mean:F2} +- {prediction.StandardDeviation:F2}");   // 1.13 +- 0.16
```

**[Covary.BayesianOptimization](src/Covary.BayesianOptimization)** finds good settings in few tries, when each try is slow or costly, such as an experiment or a simulation. It says what to try next, you run it, and you report the score.

```csharp
using Covary.BayesianOptimization;

var search = new BayesianOptimizer(lower: [0], upper: [10], Goal.Minimize, new Random(1));
for (var i = 0; i < 10; i++)
{
    var next = search.Suggest();
    search.Observe(next, score: Math.Pow(next[0] - 3, 2));   // in place of an hour in the laboratory
}

Console.WriteLine($"{search.Best.X[0]:F2}");   // 3.00
```

**[Covary.Plots](src/Covary.Plots)** draws lines, points with error bars, bars, histograms, box plots, uncertainty bands, heat maps, contours, fields of arrows and simple shapes as SVG, one plot or several in a figure.

```csharp
using Covary.Plots;

var plot = new Plot { Title = "Sine wave", XLabel = "Radians" };
plot.Function(Math.Sin, 0, 2 * Math.PI);
File.WriteAllText("sine.svg", plot.ToSvg());
```

**[Covary.Data](src/Covary.Data)** reads a CSV file into your own type. A missing or badly written value is an error that names the record and the column, unless you allow a missing one. It is never a silent 0.

```csharp
using Covary.Data;

using var file = new StringReader("hour,height\n0,0.08\n1,0.84");
var heights = Csv.Read(file, row => row.Double("height"));
Console.WriteLine(heights.Max());   // 0.84
```

## Install

```sh
dotnet add package Covary.Numerics            # the mathematics on its own
dotnet add package Covary.GaussianProcesses
dotnet add package Covary.BayesianOptimization
dotnet add package Covary.Plots
dotnet add package Covary.Data
```

**These commands fail today, because the packages are not on NuGet yet.** Until they are, clone this repository beside your project and use `dotnet add reference ../Covary/src/Covary.Numerics`, and the same for the others.

Covary.GaussianProcesses brings Covary.Numerics with it, and Covary.BayesianOptimization brings both. Covary.Numerics needs System.Numerics.Tensors, from Microsoft. Covary.Plots and Covary.Data need nothing but .NET.

## Reading the code

The code is written to be read, with the formula beside the lines that calculate it. Three files to open first:

- [Derivative.cs](src/Covary.Numerics/Calculus/Derivative.cs) finds a slope from two points, and works out how far apart they should be.
- [Cholesky.cs](src/Covary.Numerics/LinearAlgebra/Cholesky.cs) splits a matrix into a triangle times its own transpose. The example above solves its equations this way.
- [GaussianProcess.cs](src/Covary.GaussianProcesses/GaussianProcess.cs) fits the curve, and has the score that training raises.

## What it does not do

- The version is 0.1.0, so the API can still change before 1.0.0. The [change log](CHANGELOG.md) says how.
- Gaussian processes predict numbers, not categories. Every pair of readings is compared, and with many readings, twice as many take about 8 times as long to fit.
- Charts are SVG files only. There is no PNG, window or zoom.
- Covary.Data reads CSV files and does not write them. It has no table type.
- Nothing runs on a GPU.

## Build and test

You need the .NET 10 SDK.

```sh
dotnet test Covary.slnx
```

To see the website while you write a lesson, run this, and open the address that it prints. When you save a file in [content](content), the page shows the change, or the line of a mistake. It needs a Mac with Apple silicon, or Linux on an x86-64 processor.

```sh
dotnet run --project site/src/Covary.Site
```

The program at the top is [examples/Tide](examples/Tide/Program.cs). CI runs it for every pull request, and fails if this page or the picture no longer match it. [examples/Co2](examples/Co2/Program.cs) reads a CSV file, fits a line, and checks whether to trust it. [examples/Houses](examples/Houses/Program.cs) reads an untidy CSV file of made-up house sales, fits the price to the area and the district, and draws the result. [examples/Throw](examples/Throw/Program.cs) solves a differential equation to find the angle at which a ball flies furthest through air.

Covary is under the [MIT licence](LICENSE).
