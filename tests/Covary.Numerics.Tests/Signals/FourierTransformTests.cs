using Covary.Numerics.LinearAlgebra;
using Covary.Numerics.Signals;
using Complex = System.Numerics.Complex;

namespace Covary.Numerics.Tests.Signals;

public class FourierTransformTests
{
    private static readonly Complex I = Complex.ImaginaryOne;

    /// <summary>One, powers of 2, primes, products of small primes, and three with a prime factor above 175.</summary>
    public static TheoryData<int> Lengths => [1, 2, 3, 4, 5, 8, 9, 12, 15, 97, 173, 307, 360, 422, 1000, 1009, 1024];

    [Fact]
    public void Forward_WhenLengthIsFour_MatchesHandWorking()
    {
        // the four waves are [1, 1, 1, 1], [1, i, -1, -i], [1, -1, 1, -1] and [1, -i, -1, i]
        // conjugate each one and multiply it by the signal: 1 + 2 + 3 + 4 = 10, 1 - 2i - 3 + 4i = -2 + 2i,
        // 1 - 2 + 3 - 4 = -2 and 1 + 2i - 3 - 4i = -2 - 2i
        var transform = FourierTransform.Forward(Vector<Complex>.From([1, 2, 3, 4]));

        Assert.Equal([10, -2 + 2 * I, -2, -2 - 2 * I], transform.AsSpan().ToArray());
    }

    [Fact]
    public void Inverse_WhenLengthIsFour_MatchesHandWorking()
    {
        // entry 1 is (10 + i * (-2 + 2i) + 2 - i * (-2 - 2i)) / 4 = (10 - 2 + 2 - 2) / 4 = 2
        var signal = FourierTransform.Inverse(Vector<Complex>.From([10, -2 + 2 * I, -2, -2 - 2 * I]));

        Assert.Equal([1, 2, 3, 4], signal.AsSpan().ToArray());
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Forward_WhenLengthVaries_GivesTheInnerProductWithEachWave(int length)
    {
        var signal = RandomSignal(length);

        AssertClose(InnerProducts(signal), FourierTransform.Forward(signal));
    }

    [Fact]
    public void Forward_ForEveryLengthUpTo200_GivesTheInnerProductWithEachWave()
    {
        // every mix of small factors, and primes on both sides of the change of method
        for (var length = 1; length <= 200; length++)
        {
            var signal = RandomSignal(length);

            var error = RelativeError(InnerProducts(signal), FourierTransform.Forward(signal));

            Assert.True(error < 1e-14, $"{length} values: the error is {error}");
        }
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Inverse_WhenLengthVaries_ReturnsTheSignal(int length)
    {
        var signal = RandomSignal(length);

        AssertClose(signal, FourierTransform.Inverse(FourierTransform.Forward(signal)));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(5, 5)]
    [InlineData(-3, 5)] // 8 - 3
    [InlineData(-1, 7)]
    [InlineData(-4, 4)] // 4 and -4 look the same
    public void Forward_WhenSignalIsOneWave_FillsOnlyItsEntry(int wave, int entry)
    {
        var expected = new Vector<Complex>(8) { [entry] = 8 };

        AssertClose(expected, FourierTransform.Forward(Wave(wave, 8)));
    }

    [Fact]
    public void Forward_WhenLengthIsALargePrime_StaysAccurate()
    {
        const int length = 100_003;
        var expected = new Vector<Complex>(length) { [71_234] = length };

        AssertClose(expected, FourierTransform.Forward(Wave(71_234, length)));
    }

    [Theory]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(211)] // a prime, for the other method
    public void Forward_WhenSamplesAreReal_HasConjugatesInItsSecondHalf(int length)
    {
        var random = new Random(1);
        double[] samples = [.. Enumerable.Range(0, length).Select(_ => random.NextDouble() - 0.5)];

        var transform = FourierTransform.Forward([.. samples]);

        var mirrored = Vector<Complex>.Create(length, k => Complex.Conjugate(transform[(length - k) % length]));
        AssertClose(mirrored, transform);
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Forward_KeepsTheSquaredNorm_ApartFromTheLength(int length)
    {
        // Parseval's identity: sum_t(|signal_t|^2) = sum_k(|transform_k|^2) / n
        var signal = RandomSignal(length);

        var transform = FourierTransform.Forward(signal);

        Assert.Equal(1, transform.SquaredNorm / length / signal.SquaredNorm, 1e-14);
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Forward_WhenSignalsAreScaledAndAdded_ScalesAndAddsTheTransforms(int length)
    {
        var a = RandomSignal(length, seed: 1);
        var b = RandomSignal(length, seed: 2);
        var scale = 2 - 3 * I;

        var expected = scale * FourierTransform.Forward(a) + FourierTransform.Forward(b);

        AssertClose(expected, FourierTransform.Forward(scale * a + b));
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Forward_WhenSignalIsDelayed_TurnsEachEntryBack(int length)
    {
        // wave k goes round k / n of a turn per sample, so 5 samples later it is 5 * k / n of a turn behind
        var signal = RandomSignal(length);
        var delayed = Vector<Complex>.Create(length, t => signal[(t + length - 5 % length) % length]);

        // wave_k[5] = wave_5[k], as both are exp(2 * pi * i * 5 * k / n)
        var wave = Wave(5 % length, length);
        var turns = Vector<Complex>.Create(length, k => Complex.Conjugate(wave[k]));

        var expected = FourierTransform.Forward(signal).PointwiseMultiply(turns);

        AssertClose(expected, FourierTransform.Forward(delayed));
    }

    [Fact]
    public void Inverse_WhenTransformsAreMultiplied_MultipliesPolynomials()
    {
        // (1 + 2x + 3x^2) * (4 + 5x) = 4 + 13x + 22x^2 + 15x^3. The product has 4 coefficients, so add zeros up to 4
        var a = FourierTransform.Forward(Vector<Complex>.From([1, 2, 3, 0]));
        var b = FourierTransform.Forward(Vector<Complex>.From([4, 5, 0, 0]));

        AssertClose(Vector<Complex>.From([4, 13, 22, 15]), FourierTransform.Inverse(a.PointwiseMultiply(b)));
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Inverse_WhenTransformsAreMultiplied_GivesTheConvolution(int length)
    {
        var a = RandomSignal(length, seed: 1);
        var b = RandomSignal(length, seed: 2);

        // without zeros at the end, the places before the start wrap round to the end
        var expected = new Vector<Complex>(length);
        for (var s = 0; s < length; s++)
        {
            for (var t = 0; t < length; t++)
            {
                expected[(s + t) % length] += a[s] * b[t];
            }
        }

        var product = FourierTransform.Forward(a).PointwiseMultiply(FourierTransform.Forward(b));

        AssertClose(expected, FourierTransform.Inverse(product));
    }

    [Theory]
    [InlineData(200)] // 0, 0.5, 1, ..., 50 hertz
    [InlineData(422)] // 2 * 211, for the other method
    public void AmplitudeSpectrum_WhenSignalIsASumOfWaves_FindsEachOne(int count)
    {
        // a mean of -2, a sine of amplitude 3 that repeats 24 times and a cosine of 0.5 that repeats 90 times
        const double sampleRate = 100;
        var samples = Enumerable.Range(0, count)
            .Select(t => 2 * Math.PI * t / count)
            .Select(angle => -2 + 3 * Math.Sin(24 * angle) + 0.5 * Math.Cos(90 * angle))
            .ToArray();

        var spectrum = FourierTransform.AmplitudeSpectrum(samples, sampleRate);

        Assert.Equal(count / 2 + 1, spectrum.Frequencies.Length);
        Assert.Equal(count / 2 + 1, spectrum.Amplitudes.Length);
        for (var k = 0; k <= count / 2; k++)
        {
            var amplitude = k switch { 0 => 2, 24 => 3, 90 => 0.5, _ => 0 };
            Assert.Equal(k * sampleRate / count, spectrum.Frequencies[k], 1e-12);
            Assert.Equal(amplitude, spectrum.Amplitudes[k], 1e-13);
        }
    }

    [Fact]
    public void AmplitudeSpectrum_WhenCountIsOdd_StopsBelowTheNyquistFrequency()
    {
        // one turn of a cosine in 3 samples: 1, -1/2, -1/2
        var spectrum = FourierTransform.AmplitudeSpectrum([1, -0.5, -0.5], sampleRate: 3);

        Assert.Equal([0, 1], spectrum.Frequencies);
        Assert.Equal(0, spectrum.Amplitudes[0], 1e-15);
        Assert.Equal(1, spectrum.Amplitudes[1], 1e-15);
    }

    [Fact]
    public void AmplitudeSpectrum_AtTheNyquistFrequency_SeesACosineButNotASine()
    {
        // 50 hertz goes half way round in the 0.01 seconds between samples, so the cosine is 3, -3, 3, ...
        // and every sample of the sine is 0, apart from rounding
        var times = Enumerable.Range(0, 8).Select(t => t / 100.0).ToArray();
        var cosine = times.Select(time => 3 * Math.Cos(2 * Math.PI * 50 * time)).ToArray();
        var sine = times.Select(time => 3 * Math.Sin(2 * Math.PI * 50 * time)).ToArray();

        var ofCosine = FourierTransform.AmplitudeSpectrum(cosine, sampleRate: 100);
        var ofSine = FourierTransform.AmplitudeSpectrum(sine, sampleRate: 100);

        Assert.Equal([0, 12.5, 25, 37.5, 50], ofCosine.Frequencies);
        Assert.All(ofCosine.Amplitudes[..4], amplitude => Assert.Equal(0, amplitude, 1e-14));
        Assert.Equal(3, ofCosine.Amplitudes[4], 1e-14);
        Assert.All(ofSine.Amplitudes, amplitude => Assert.Equal(0, amplitude, 1e-14));
    }

    [Fact]
    public void AmplitudeSpectrum_WhenFrequencyIsHalfwayBetweenTwo_LeaksIntoBoth()
    {
        // against a wave of 20 hertz, one of 20.5 moves half way round the circle in a second. The average of the
        // points on a half circle is 2 / pi = 0.64 from the centre. The wave at -20.5 adds a little to that
        var samples = Enumerable.Range(0, 100).Select(t => Math.Sin(2 * Math.PI * 20.5 * t / 100)).ToArray();

        var spectrum = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 100);

        Assert.Equal(2 / Math.PI, spectrum.Amplitudes[20], 0.02);
        Assert.Equal(2 / Math.PI, spectrum.Amplitudes[21], 0.02);
        Assert.InRange(spectrum.Amplitudes.Max(), 0.62, 0.66);
    }

    [Fact]
    public void AmplitudeSpectrum_WhenASmallWaveIsBesideALargeOne_NeedsAWindowToShowIt()
    {
        // the large wave repeats 200.5 times, and the small one, with an amplitude of 0.001, 250 times
        double[] samples = [.. Enumerable.Range(0, 1000)
            .Select(t => 2 * Math.PI * t / 1000)
            .Select(angle => Math.Sin(200.5 * angle) + 0.001 * Math.Sin(250 * angle))];

        // the large one leaks 6 times as much there, and hides it
        var plain = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 1000);
        Assert.True(plain.Amplitudes[250] < plain.Amplitudes[249]);
        Assert.InRange(plain.Amplitudes[250], 0.005, 0.007);

        var hann = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 1000, Window.Hann);
        Assert.Equal(0.001, hann.Amplitudes[250], 1e-5);
        Assert.Equal(0, hann.Amplitudes[240], 1e-5);

        // the large one has a mean of 0.0014, and a weighted mean of nearly 0. Taking out the first would leave a false
        // wave of that size at 1 hertz, above the small one
        Assert.All(hann.Amplitudes[1..150], amplitude => Assert.Equal(0, amplitude, 1e-5));
    }

    [Fact]
    public void AmplitudeSpectrum_WhenSamplesAreLarge_KeepsTheDigitsOfASmallWave()
    {
        // doubles near 1e12 are 1e-4 apart, but a total of 1,000 of them would round by about as much as the wave
        double[] samples =
            [.. Enumerable.Range(0, 1000).Select(t => 1e12 + 1e-3 * Math.Sin(2 * Math.PI * 50 * t / 1000))];

        var spectrum = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 1000, Window.Hann);

        Assert.Equal(1e-3, spectrum.Amplitudes[50], 1e-4);
        Assert.Equal(0, spectrum.Amplitudes[1], 1e-4);
    }

    [Theory]
    [InlineData(Window.None, 0.6366, 0.001)] // 2 / pi
    [InlineData(Window.Hann, 0.8488, 0.001)] // 8 / (3 * pi)
    [InlineData(Window.FlatTop, 1, 0.002)]
    public void AmplitudeSpectrum_WhenFrequencyIsHalfwayBetweenTwo_IsTooLowByWhatTheWindowSays(
        Window window, double expected, double tolerance)
    {
        double[] samples = [.. Enumerable.Range(0, 1000).Select(t => Math.Sin(2 * Math.PI * 200.5 * t / 1000))];

        var spectrum = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 1000, window);

        Assert.Equal(expected, spectrum.Amplitudes.Max(), tolerance);
    }

    [Theory]
    [InlineData(Window.Hann, 200, 1.5)] // -1/4 of a wave on both sides, and 1/2 in the middle
    [InlineData(Window.Hann, 422, 1.5)]
    [InlineData(Window.FlatTop, 200, 2.8989)] // 3 * 0.41663158 / 2 / 0.21557895
    public void AmplitudeSpectrum_WhenAWaveFits_KeepsItsAmplitudeInAWindow(Window window, int count, double beside)
    {
        double[] samples =
            [.. Enumerable.Range(0, count).Select(t => 100 + 3 * Math.Sin(2 * Math.PI * 24 * t / count))];

        var amplitudes = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 100, window).Amplitudes;

        Assert.Equal(3, amplitudes[24], 1e-12);
        Assert.Equal(beside, amplitudes[23], 1e-4);
        Assert.Equal(beside, amplitudes[25], 1e-4);

        // the mean stays at frequency 0
        Assert.Equal(100, amplitudes[0], 1e-12);
        Assert.All(amplitudes[1..19], amplitude => Assert.Equal(0, amplitude, 1e-12));
    }

    [Fact]
    public void AmplitudeSpectrum_WhenThereIsAWindow_MatchesSciPy()
    {
        double[] samples = [3, 1, 4, 1, 5, 9, 2, 6];

        // from scipy.signal.periodogram with scaling='spectrum' and detrend=False, for the samples minus
        // sum(w * x) / sum(w) with w = get_window('hann', 8) or 'flattop'
        // that is a mean square, which is amplitude^2 / 2 for a wave and amplitude^2 at the Nyquist frequency
        // the first number is the mean, 31 / 8
        double[] hann = [3.875, 2.303872453767978, 3.2079425740315894, 3.1768966387940694, 0.39016504294495524];
        double[] flatTop = [3.875, 2.958015729679697, 4.302727307978496, 2.676430933473422, 0.07508376209884879];

        AssertAmplitudes(hann, Window.Hann);
        AssertAmplitudes(flatTop, Window.FlatTop);

        void AssertAmplitudes(double[] expected, Window window)
        {
            var actual = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 8, window).Amplitudes;
            for (var k = 0; k < expected.Length; k++) Assert.Equal(expected[k], actual[k], 1e-14);
        }
    }

    [Theory]
    [InlineData(Window.None)]
    [InlineData(Window.Hann)]
    [InlineData(Window.FlatTop)]
    public void AmplitudeSpectrum_WhenThereAreOneOrTwoSamples_IsFinite(Window window)
    {
        // the only weight of Hann for one sample is 0
        Assert.Equal([5], FourierTransform.AmplitudeSpectrum([5], sampleRate: 1, window).Amplitudes);

        // 4 and 6 are 5 - 1 and 5 + 1, a wave of amplitude 1 at the Nyquist frequency
        // the weights of Hann are 0 and 1, so the weighted mean is 6 and leaves nothing. FlatTop is close to that
        var two = FourierTransform.AmplitudeSpectrum([4, 6], sampleRate: 1, window).Amplitudes;
        Assert.Equal(5, two[0]);
        Assert.Equal(window == Window.None ? 1 : 0, two[1], 0.002);
    }

    [Fact]
    public void AmplitudeSpectrum_WhenThereIsNoSuchWindow_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "window", () => FourierTransform.AmplitudeSpectrum([1, 2], sampleRate: 1, (Window)99));
    }

    [Fact]
    public void AmplitudeSpectrum_WhenFrequencyIsAboveTheNyquistFrequency_ShowsItsAlias()
    {
        // at t = 0, 0.01, 0.02, ... a 70 hertz cosine has the same values as one of 30 hertz
        var samples = Enumerable.Range(0, 100).Select(t => Math.Cos(2 * Math.PI * 70 * t / 100)).ToArray();

        var spectrum = FourierTransform.AmplitudeSpectrum(samples, sampleRate: 100);

        Assert.Equal(30, spectrum.Frequencies[Array.IndexOf(spectrum.Amplitudes, spectrum.Amplitudes.Max())]);
    }

    [Fact]
    public void Transform_WhenThereAreNoValues_ThrowsArgumentException()
    {
        var empty = new Vector<Complex>(0);

        Assert.Throws<ArgumentException>("signal", () => FourierTransform.Forward(empty));
        Assert.Throws<ArgumentException>("transform", () => FourierTransform.Inverse(empty));
        Assert.Throws<ArgumentException>("samples", () => FourierTransform.AmplitudeSpectrum([], sampleRate: 1));
    }

    [Fact]
    public void Transform_WhenAValueIsNotFinite_NamesItsPosition()
    {
        var values = Vector<Complex>.From([1, 2, new Complex(0, double.NaN)]);

        var forward = Assert.Throws<ArgumentException>("signal", () => FourierTransform.Forward(values));
        var inverse = Assert.Throws<ArgumentException>("transform", () => FourierTransform.Inverse(values));
        var spectrum = Assert.Throws<ArgumentException>(
            "samples", () => FourierTransform.AmplitudeSpectrum([1, double.PositiveInfinity], sampleRate: 1));

        Assert.Contains("signal[2]", forward.Message);
        Assert.Contains("transform[2]", inverse.Message);
        Assert.Contains("samples[1]", spectrum.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void AmplitudeSpectrum_WhenSampleRateIsNotUsable_ThrowsArgumentOutOfRangeException(double sampleRate)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            "sampleRate", () => FourierTransform.AmplitudeSpectrum([1, 2], sampleRate));
    }

    /// <summary>wave_k[t] = exp(2 * pi * i * k * t / n)</summary>
    private static Vector<Complex> Wave(int k, int n) =>
        Vector<Complex>.Create(n, t => Complex.FromPolarCoordinates(1, 2 * Math.PI * ((long)k * t % n) / n));

    /// <summary>The transform by its definition, which takes n^2 products.</summary>
    private static Vector<Complex> InnerProducts(Vector<Complex> signal)
    {
        // wave k goes round k times as fast as wave 1, so wave_k[t] = wave_1[k * t]
        var n = signal.Length;
        var wave = Wave(1, n);

        return Vector<Complex>.Create(n, k => Vector<Complex>.Create(n, t => wave[k * t % n]).InnerProduct(signal));
    }

    private static Vector<Complex> RandomSignal(int length, int seed = 1)
    {
        var random = new Random(seed);

        return Vector<Complex>.Create(length, _ => new Complex(random.NextDouble() - 0.5, random.NextDouble() - 0.5));
    }

    /// <summary>
    /// Allows an error of 1e-14 of the length of the vector. One product is rounded by about 1e-16, and there are only
    /// a few times log2(n) rounds of them.
    /// </summary>
    private static void AssertClose(Vector<Complex> expected, Vector<Complex> actual) =>
        Assert.Equal(0, RelativeError(expected, actual), 1e-14);

    private static double RelativeError(Vector<Complex> expected, Vector<Complex> actual) =>
        (actual - expected).Norm / expected.Norm;
}
