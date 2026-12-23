# Covary.Data

Reads CSV files into your own types, for .NET 10. A missing or badly written value never turns into a 0. It is an error that names the record and the column, unless you allow a missing one, as `DoubleOrNull` does.

```csharp
using Covary.Data;

using var file = new StringReader("""
    date,station,degrees
    2024-02-28,North,8.1
    2024-02-29,North,
    2024-03-01,North,9.0
    """);

var readings = Csv
    .Read(file, row => new Reading(row.Date("date"), row.String("station"), row.DoubleOrNull("degrees")))
    .ToList();

Console.WriteLine(readings.Count(reading => reading.Degrees is null));                // 1
Console.WriteLine($"{readings.Max(reading => reading.Degrees):F1}");                  // 9.0
Console.WriteLine($"{readings[^1].Date.DayNumber - readings[0].Date.DayNumber} days");   // 2 days

record Reading(DateOnly Date, string Station, double? Degrees);
```

- For a file on disk, use `File.OpenText("readings.csv")` in place of the `StringReader`.
- Columns are found by name, so their order does not matter, and those you do not ask for are ignored. Records are read as you go through them, so use the result before closing the file.
- If comments stand above the names of the columns, call `file.ReadLine()` once for each of those lines before `Csv.Read`. Errors then count from the names of the columns, which are record 1.
- An empty field is missing. For other texts that mean the same, add `missing: "n/a"` or `missing: ["n/a", "-"]` to `Read`. An empty field in quotes is only missing if you list `""`.
- Each method that reads a value has a partner ending in `OrNull`, which gives null for a missing one. `ConvertOrNull` is only for value types, such as numbers and dates.
- `row.Date("date")` reads only dates such as 2024-03-01. For 03/04/2024, `row.Convert("date", text => DateOnly.ParseExact(text, "dd/MM/yyyy", CultureInfo.InvariantCulture))` says which way round it is. If your own function throws, the error still names the record and the column.
- `row.Timestamp("time")` reads a date and time with an offset, such as 2024-03-01T09:30:00Z.
- `row.Int("count")` reads a whole number.
- `row.GroupedDouble("price")` reads 1,250.5 and refuses 1,5. Do not use it for a file with decimal commas, where 1,250 means 1.25.
- For other separators, very large files or many options, use [CsvHelper](https://www.nuget.org/packages/CsvHelper) or [Sep](https://www.nuget.org/packages/Sep).
