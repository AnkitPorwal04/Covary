# Covary.Plots

Charts of data and functions, drawn as SVG for .NET 10. It needs no other package.

```csharp
using Covary.Plots;

double[] hours = [1, 2, 3, 4, 5];
double[] marks = [52, 55, 61, 64, 68];

var plot = new Plot { Title = "Marks after revision", XLabel = "Hours", YLabel = "Marks" };
plot.Scatter(hours, marks, label: "Students");
plot.Function(x => 47.7 + 4.1 * x, 0, 6, label: "Fitted line", color: PlotColor.Rust);

File.WriteAllText("marks.svg", plot.ToSvg());
```

For a report, Word and PowerPoint of Microsoft 365 take the SVG as it is, with Insert > Pictures, and it stays sharp at any size. A README on GitHub shows it with `![Marks](marks.svg)`, and one on NuGet needs its full address on raw.githubusercontent.com. The end of this page makes a PNG.

The methods take an array, a slice such as `values[..10]`, or `[1, 2, 3]`. With a `List<double>`, write `[.. values]`. Each series takes the next colour, unless you give it one of the names in `PlotColor`, or your own, as in `PlotColor.FromHex("#7a3e9d")`.

| To draw | Use |
| --- | --- |
| points, lines and functions | `Scatter`, `Line`, `Function` |
| a band, or the area under a curve | `FillBetween`, `FillUnder` |
| groups and counts | `Bars`, `Histogram`, `BoxPlot` |
| uncertainty at each point | `ErrorBars` |
| a line across the plot | `LineAtX`, `LineAtY` |
| a height over two inputs | `HeatMap`, `Contours` |
| directions | `VectorField`, `SlopeField` |
| shapes and words | `Segment`, `Arrow`, `Circle`, `Rectangle`, `Polygon`, `Text`, and `Axes = false` for no axes |
| dates, or powers of 10 | `DateX`, `LogX`, `LogY` |
| the range of an axis | `XLimits`, `YLimits`, and `EqualScales` for one scale on both |
| several plots in one file | `Figure` |

With `DateX`, the x axis has dates and times, and `Plot.ToX` gives the place of a `DateOnly` or a `DateTime` on it. A NaN leaves a gap in a line, so a missing reading does not look like a 0. If the row itself is absent, the line goes straight across, so add one with a NaN:

```csharp
using Covary.Plots;

DateOnly[] dates = [.. Enumerable.Range(0, 7).Select(day => new DateOnly(2024, 2, 26).AddDays(day))];
double[] x = [.. dates.Select(Plot.ToX)];
double[] degrees = [7.2, 8.1, 6.8, double.NaN, 9.0, 10.3, 9.4];

var week = new Plot { Title = "Temperature at noon", YLabel = "Degrees", DateX = true };
week.FillBetween(x, [5, 5, 5, 5, 6, 6, 6], [9, 9, 9, 9, 10, 10, 10], label: "Usual range");
week.Line(x, degrees, label: "This week");
week.LineAtX(Plot.ToX(new DateOnly(2024, 3, 1)), label: "First day of spring");

File.WriteAllText("week.svg", week.ToSvg());
```

No time zone is looked at. For a `DateTimeOffset`, pass its `UtcDateTime`, or its `DateTime` for the local clock.

A histogram shows the shape of one group of values, and a box plot compares several. Each box holds the middle half of a group, with a line at its median, and values far outside the box are dots. A `Figure` puts plots side by side, or in rows, as in `new Figure([a, b], [c])`:

```csharp
using Covary.Plots;

double[] control = [4.1, 5.0, 5.2, 5.6, 5.9, 6.3, 6.4, 7.2];
double[] treated = [5.8, 6.6, 7.0, 7.1, 7.5, 7.9, 8.3, 11.6];

var shape = new Plot { Title = "Growth of the control group", XLabel = "Centimetres" };
shape.Histogram(control, bins: 4);
var groups = new Plot { Title = "Growth in two weeks", YLabel = "Centimetres" };
groups.BoxPlot(["Control", "Treated"], [control, treated]);

File.WriteAllText("growth.svg", new Figure([shape, groups]).ToSvg());
```

Error bars take a margin each way, or the two ends of an interval. On a log axis, a steady decay is a straight line:

```csharp
using Covary.Plots;

var decay = new Plot { Title = "Counts from a source", XLabel = "Minutes", LogY = true };
decay.ErrorBars([0, 5, 10, 15], [980, 410, 160, 71], margins: [31, 20, 13, 8], label: "One standard deviation");
decay.ErrorBars([20], [30], lower: [20], upper: [43], label: "95% interval");

File.WriteAllText("decay.svg", decay.ToSvg());
```

A height over two inputs can be a heat map, contour lines, or both. Arrows can show which way it rises:

```csharp
using Covary.Plots;

double Hill(double x, double y) => Math.Exp(-x * x - 2 * y * y);

var map = new Plot { Title = "A hill", EqualScales = true };
map.HeatMap(Hill, (-2, 2), (-2, 2));
map.Contours(Hill, (-2, 2), (-2, 2));
map.VectorField((x, y) => (-2 * x * Hill(x, y), -4 * y * Hill(x, y)), (-2, 2), (-2, 2), PlotColor.White);

File.WriteAllText("hill.svg", map.ToSvg(width: 640, height: 560));
```

Where only a PNG will do, Chrome makes one. 800,450 is the usual size of a chart, so write yours if you gave `ToSvg` another or drew a `Figure`: both numbers are in the first line of the SVG. The 2 makes the PNG twice as wide and high. On a Mac:

```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --screenshot=marks.png --window-size=800,450 --force-device-scale-factor=2 marks.svg
```

In PowerShell on Windows, begin with `& "C:\Program Files\Google\Chrome\Application\chrome.exe"`, and give both files their full path. On Linux it is `google-chrome`.
