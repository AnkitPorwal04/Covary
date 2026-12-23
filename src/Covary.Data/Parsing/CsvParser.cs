using System.Text;

namespace Covary.Data.Parsing;

/// <summary>Splits CSV text into records and fields. It knows nothing about headers or types.</summary>
internal sealed class CsvParser(TextReader input)
{
    // TextReader.Read returns this instead of a character when there is nothing left
    private const int EndOfInput = -1;

    private const char ByteOrderMark = '\uFEFF';

    // Splitting on commas and line breaks fails as soon as a field is quoted: "Leeds, UK" is one field, not two.
    // Whether a comma is a separator or text depends on the quotes before it, so we read one character at a time
    // and remember where in the field we are:
    //
    //   Start      -- quote -->       Quoted
    //   Start      -- other text -->  Unquoted
    //   Quoted     -- quote -->       AfterQuote
    //   AfterQuote -- quote -->       Quoted, because "" inside quotes means one quote
    //
    // A comma or a line break ends the field in every state except Quoted, where it is text.
    private enum State
    {
        Start,
        Unquoted,
        Quoted,

        // the quote just read either closed the field or is the first half of ""
        // only the next character can tell
        AfterQuote
    }

    /// <summary>The number of the last record read. The first record is 1, and it is 0 before any read.</summary>
    public int RecordNumber { get; private set; }

    /// <summary>
    /// Reads the next record, or returns null at the end of the input.
    /// A field with nothing in it is null. A quoted empty field is an empty string.
    /// </summary>
    public string?[]? ReadRecord()
    {
        var first = input.Read();

        // StreamReader removes the mark, but text decoded with Encoding.GetString still has it
        // it would become an invisible part of the first name in the header
        if (RecordNumber == 0 && first == ByteOrderMark) first = input.Read();

        // the end only means "no more records" here. After a comma there is still one empty field to come
        if (first == EndOfInput) return null;

        RecordNumber++;

        var fields = new List<string?> { ReadField(first, out var end) };
        while (end == ',')
        {
            fields.Add(ReadField(input.Read(), out end));
        }

        // a Windows line break is two characters, so take the second one too
        if (end == '\r' && input.Read() != '\n') throw Error("a carriage return must be followed by a line feed");

        return [.. fields];
    }

    /// <summary>Reads one field from its first character, and returns the character that ended it in end.</summary>
    private string? ReadField(int first, out int end)
    {
        var text = new StringBuilder();
        var state = State.Start;
        var next = first;

        while (state == State.Quoted || !EndsField(next))
        {
            state = Step(state, next, text);
            next = input.Read();
        }

        end = next;
        return state == State.Start ? null : text.ToString();
    }

    private static bool EndsField(int next) => next is ',' or '\r' or '\n' or EndOfInput;

    /// <summary>Adds the next character to the text if it belongs there, and returns the new state.</summary>
    private State Step(State state, int next, StringBuilder text)
    {
        if (next == '"')
        {
            switch (state)
            {
                case State.Start:
                    return State.Quoted;
                case State.Quoted:
                    return State.AfterQuote;
                case State.AfterQuote:
                    text.Append('"');
                    return State.Quoted;
                default:
                    throw Error("only a field that starts with a quote can contain one");
            }
        }

        // the end of the input ends every other field, so it only gets here from inside quotes
        if (next == EndOfInput) throw Error("a quoted field is never closed");
        if (state == State.AfterQuote) throw Error("a closing quote must be followed by a comma or a line break");

        text.Append((char)next);
        return state == State.Quoted ? State.Quoted : State.Unquoted;
    }

    private InvalidDataException Error(string problem) => new($"Record {RecordNumber}: {problem}");
}
