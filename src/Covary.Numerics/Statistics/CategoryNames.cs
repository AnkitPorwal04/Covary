namespace Covary.Numerics.Statistics;

/// <summary>The check for names that a person typed, such as those of districts or schools.</summary>
internal static class CategoryNames
{
    /// <summary>
    /// Checks that no two names are the same apart from capitals and spaces. The owner of the names, such as
    /// 'district', goes in the message.
    /// </summary>
    public static void CheckNoneAlike(IEnumerable<string> names, string owner, string parameter)
    {
        // Morley and MORLEY are probably one place, but would count as two, and the answer would not look wrong
        var alike = names
            .GroupBy(name => WithoutSpaces(name), StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault(group => group.Count() > 1);

        if (alike is not null)
            throw new ArgumentException(
                $"{owner} has '{string.Join("' and '", alike)}', which differ only in capitals or spaces. Make them " +
                "the same, or give them names that differ in more than that", parameter);

        // a tab or a non-breaking space looks like an ordinary one when printed
        static string WithoutSpaces(string text) => string.Concat(text.Where(c => !char.IsWhiteSpace(c)));
    }
}
