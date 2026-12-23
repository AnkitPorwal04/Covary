using Covary.Numerics.LinearAlgebra;

namespace Covary.Numerics.Tests.LinearAlgebra;

// its threads would slow down the tests beside it, so it runs after them, alone
[CollectionDefinition(nameof(RunsAlone), DisableParallelization = true)]
public class RunsAlone;

[Collection(nameof(RunsAlone))]
public class MatrixCollectionTests
{
    [Fact]
    public void Multiply_WhenAGarbageCollectionMovesTheResult_KeepsItsLastEntries()
    {
        // if a collection moved a row while it was being written, its last entries went to the old place
        // https://github.com/dotnet/runtime/issues/138268
        // about 1 product in 20,000 was wrong, with many threads and much garbage. So this takes a few seconds, and
        // more if no other test has run before it, because .NET then has to optimise the loop first
        const int products = 100_000;
        var (started, wrong) = (0, 0);
        var ones = Matrix<double>.Create(1, 2000, (_, _) => 1);
        var columns = Matrix<double>.Create(2000, 70, (_, _) => 1);

        var threads = Enumerable.Range(0, 24).Select(_ => new Thread(() =>
        {
            while (Interlocked.Increment(ref started) <= products && Volatile.Read(ref wrong) == 0)
            {
                // every entry adds up 2000 ones
                if ((ones * columns).Row(0).ContainsAnyExcept(2000)) Interlocked.Increment(ref wrong);

                GC.KeepAlive(new byte[2000]); // garbage, so that the next collection comes sooner
            }
        })).ToList();
        threads.ForEach(thread => thread.Start());
        threads.ForEach(thread => thread.Join());

        Assert.Equal(0, wrong);
    }
}
