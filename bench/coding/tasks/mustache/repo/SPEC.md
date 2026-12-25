# Template language

Tags are written between `{{` and `}}`. Spaces around the name and after the symbol are ignored.

| Tag | Meaning |
|---|---|
| `{{name}}` | The value, with `&`, `<`, `>`, `"` and `'` escaped as `&amp;` `&lt;` `&gt;` `&quot;` `&#39;` |
| `{{{name}}}` or `{{&name}}` | The value, not escaped |
| `{{#name}}…{{/name}}` | Section |
| `{{^name}}…{{/name}}` | Inverted section: rendered once if the value is false or an empty list |
| `{{! text }}` | Comment, which may span lines and may be empty |
| `{{>name}}` | Partial; an unknown one renders nothing |

## Values
Data is made of `[String: Any]`, `[Any]` (and other Swift arrays and string-keyed dictionaries), `String`, `Bool`, `Int`,
`Double` and `nil`. A whole `Double` prints without a decimal point (`3.0` is `3`), a `Bool` prints `true` or `false`,
and `nil`, a missing name, a list and a dictionary print nothing.

False values are `nil`, a missing name, `false` and an empty list. Everything else is true, including `0` and `""`.

## Sections
- A list renders the section once per item, with the item as the new context.
- Any other true value renders it once with that value as the new context.
- `{{.}}` is the current context itself.

## Names
A name is looked up in the current context, then in each surrounding one, and the first dictionary that has the key
is used, even if its value is `nil`. For a dotted name such as `a.b.c`, only `a` is looked up like this. The rest
must be found step by step inside that value; otherwise the name is missing.

## Lines
A section, inverted section, closing, comment or partial tag that is alone on its line (only spaces and tabs around it)
removes the whole line, including its line break (`\n` or `\r\n`) and also on the first line or on a last line without a line break.
A tag that spans lines is alone if only spaces and tabs come before it on its first line and after it on its last line.
Value tags never remove a line, and neither do two tags on one line.

If a partial tag is alone on its line, the spaces and tabs before it are added before every line of the partial's
template, but not inside values that contain line breaks. A partial may include itself. Partials see the current context.

## Errors
Problems are found by `init`, not `render`. Lines count from 1 at the start of the tag. If there are several, the first in
reading order counts, and an unclosed section counts only after the rest was read without a problem. If several sections
are unclosed, report the innermost. The name in an error has no spaces around it.
