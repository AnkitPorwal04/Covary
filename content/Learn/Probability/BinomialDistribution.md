# Binomial distribution

PLACEHOLDER. The number of successes in several trials, each like [one flip of a coin](BernoulliDistribution.md).

## Several trials

PLACEHOLDER. Choose which $k$ of the $n$ trials succeed, then multiply their probabilities.

$$
P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}
$$

PLACEHOLDER. Two heads in three flips are HHT, HTH or THH. Each has probability $0.6^2 \times 0.4 = 0.144$.

```csharp
using Covary.Numerics.Distributions;
using Covary.Plots;

var flips = new Binomial(trials: 3, successProbability: 0.6);
Show($"{flips.Probability(2):F3}");
```

## Shape

PLACEHOLDER. Change the probability of heads, and the tallest bar moves.

```csharp
var probability = Slider("Probability of heads", from: 0, to: 1, step: 0.05, start: 0.6);
var tenFlips = new Binomial(trials: 10, probability);

double[] heads = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
double[] probabilities = [.. heads.Select(count => tenFlips.Probability((int)count))];

var plot = new Plot { Title = "Heads in 10 flips", XLabel = "Heads", YLabel = "Probability" };
plot.Bars(heads, probabilities);
Show(plot);
```
