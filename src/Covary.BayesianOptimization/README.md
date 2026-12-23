# Covary.BayesianOptimization

Finds good settings in few tries, for .NET 10. Use it when each try is slow or costly, such as an oven's temperature and time, a simulation that takes an hour, or the settings of a machine learning model. It says what to try next, you run it, and you report the score.

```csharp
using Covary.BayesianOptimization;

// oven temperature from 150 to 250 degrees, and 10 to 60 minutes
var search = new BayesianOptimizer(lower: [150, 10], upper: [250, 60], Goal.Maximize, new Random(1));

for (var i = 0; i < 15; i++)
{
    var next = search.Suggest();
    search.Observe(next, score: Bake(next[0], next[1]));
}

Console.WriteLine($"{search.Best.X[0]:F0} degrees for {search.Best.X[1]:F0} minutes: {search.Best.Score:F1}");   // 200 degrees for 35 minutes: 10.0

// in place of baking a loaf and tasting it. The best is 10, at 200 degrees for 35 minutes
static double Bake(double degrees, double minutes) =>
    10 - Math.Pow((degrees - 200) / 20, 2) - Math.Pow((minutes - 35) / 10, 2);
```

After each score it fits a Gaussian process, and suggests the point with the largest expected improvement on the best so far. That can be close to a good try, or where nothing is known yet.

- `Goal.Minimize` is for a low score that is good, such as a cost.
- If you try something other than the suggestion, such as a rounded temperature, pass what you really tried to `Observe`.
- If the inputs make a try fail, pass it to `ObserveFailure`, and the search keeps away from them. That is also better than a score that is far worse than all others, such as a simulation that blew up.
- If a try fails by chance, such as in a power cut, do not report it. `Suggest` gives the same one again.
- To go on another day, keep the tries and their scores, and pass them to `Observe` of a new optimiser first.
- `Predict` gives the score to expect at any point, and how unsure that is.
- Scores may be noisy. Then the best one is partly luck, so try it again before you trust it.

It suits 1 to about 6 inputs that can take any value in a range, and up to about 200 tries. If a try takes less than a second, a simpler search with many more tries is a better choice, such as `NelderMead` in Covary.Numerics.
