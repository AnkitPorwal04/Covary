# Bernoulli distribution

PLACEHOLDER. One trial, such as one flip of a coin, that succeeds with probability $p$.

## Mean

PLACEHOLDER. A success counts as 1 and a failure as 0, so the mean is $p$.

```csharp
using Covary.Numerics.Distributions;

var coin = new Bernoulli(0.6);
Show($"{coin.Mean:F1}");
```

PLACEHOLDER. Next, [add up several trials](BinomialDistribution.md#several-trials).
